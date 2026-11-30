/**
 * ESP32 + HX711 Smart Shelf Weight Node Firmware (BOM v1 / Sprint 03-04 Ready)
 * Project: Disagreement-Aware Vision and Weight Sensor Fusion for AIoT Smart Shelf Inventory Monitoring
 *
 * Features:
 *  - Reads 24-bit ADC values from HX711 connected to 5kg/10kg bar load cells
 *  - Persistent NVS Storage via `Preferences.h`: automatically saves/restores
 *    `calibrationFactor` and `tareOffset` across power cycles (`S03-C1`)
 *  - 5-sample Median Filter + 5-sample Moving Average Filter (`S03-C2`)
 *  - Settling State Machine (rolling standard deviation `std_grams` & `is_settled`)
 *  - Interactive Serial Calibration & Stream Mode Control:
 *      `t`     -> Tare scale to 0.0g and persist `tareOffset` to NVS
 *      `c 350` -> Calibrate against known reference mass (e.g., 350g) & save to NVS
 *      `r`     -> Reset NVS calibration defaults
 *      `csv`   -> Switch Serial output to CSV (`timestamp_ms,raw_grams,filtered_grams,std_grams,is_settled,sensor_online`)
 *      `json`  -> Switch Serial output back to JSON (default, matches MQTT payload)
 *      `s`     -> Print current NVS calibration status
 *      `h`     -> Print command help
 *  - Event-Driven + Heartbeat MQTT JSON Publisher compatible with `fusion/schemas.py` (`WeightReading`)
 *
 * Wiring (ESP32 30-Pin NodeMCU + Terminal Adapter):
 *  - HX711 VCC  -> 3.3V (logic-safe 3.3V operation)
 *  - HX711 GND  -> GND
 *  - HX711 DOUT -> GPIO 16 (Slot 1; optional Slot 2 = GPIO 17, Slot 3 = GPIO 18)
 *  - HX711 SCK  -> GPIO 4  (Shared clock across HX711 channels if expanded to 3 slots)
 *  - HX711 RATE -> GND     (10 SPS low-noise mode recommended for shelf inventory)
 */

#include <Arduino.h>
#include <WiFi.h>
#include <PubSubClient.h>
#include <HX711.h>
#include <Preferences.h>
#include <math.h>

// ---------------------- USER CONFIGURATION ----------------------
const char* WIFI_SSID     = "YOUR_WIFI_SSID";
const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";
const char* MQTT_BROKER   = "192.168.1.100";
const int   MQTT_PORT     = 1883;
const char* SHELF_ID      = "shelf_01";
const char* MQTT_TOPIC    = "smart_shelf/shelf_01/weight";

// HX711 GPIO Pins (Slot 1 primary)
const int PIN_HX711_DOUT  = 16;
const int PIN_HX711_SCK   = 4;

// NVS Namespace & Default Calibration
const char* NVS_NAMESPACE            = "smart_shelf";
const float DEFAULT_CALIBRATION_FACT = 420.5f; // Default for 5kg load cell; refine via `c 350`

// Filtering & Event-Trigger Hyperparameters
const int   MEDIAN_WIN              = 5;
const int   MEAN_WIN                = 5;
const float SETTLE_STD_THRESHOLD_G  = 5.0f;
const int   MIN_SETTLED_SAMPLES     = 3;
const float EVENT_DELTA_THRESHOLD_G = 25.0f;
const unsigned long SAMPLE_INTERVAL_MS    = 150;
const unsigned long HEARTBEAT_INTERVAL_MS = 5000;

// ---------------------- GLOBAL STATE ----------------------
HX711 scale;
Preferences prefs;
WiFiClient espClient;
PubSubClient mqttClient(espClient);

float calibrationFactor = DEFAULT_CALIBRATION_FACT;
long  tareOffset        = 0;
bool  serialCsvMode     = false; // false = JSON line (default), true = CSV stream (`S03-C2`)

float rawBuf[MEDIAN_WIN] = {0};
float medBuf[MEAN_WIN]   = {0};
int   rawIdx = 0;
int   medIdx = 0;
int   sampleCount = 0;
int   settledStreak = 0;

float lastPublishedGrams = -9999.0f;
bool  lastPublishedSettled = false;
unsigned long lastSampleTimeMs = 0;
unsigned long lastPublishTimeMs = 0;

// ---------------------- NVS PERSISTENCE HELPERS (`S03-C1`) ----------------------
void loadCalibrationFromNVS() {
  prefs.begin(NVS_NAMESPACE, true); // read-only
  calibrationFactor = prefs.getFloat("cal_factor", DEFAULT_CALIBRATION_FACT);
  tareOffset        = prefs.getLong("tare_offset", 0L);
  bool hasSaved     = prefs.getBool("initialized", false);
  prefs.end();

  if (!isfinite(calibrationFactor) || fabs(calibrationFactor) < 1.0f) {
    calibrationFactor = DEFAULT_CALIBRATION_FACT;
  }

  if (hasSaved) {
    Serial.printf("[NVS] Loaded calibrationFactor=%.4f, tareOffset=%ld\n",
                  calibrationFactor, tareOffset);
  } else {
    Serial.printf("[NVS] No saved calibration found; using defaultFactor=%.4f\n",
                  calibrationFactor);
  }
}

void saveCalibrationToNVS() {
  prefs.begin(NVS_NAMESPACE, false); // read-write
  prefs.putFloat("cal_factor", calibrationFactor);
  prefs.putLong("tare_offset", tareOffset);
  prefs.putBool("initialized", true);
  prefs.end();
  Serial.printf("[NVS] Saved calibrationFactor=%.4f, tareOffset=%ld\n",
                calibrationFactor, tareOffset);
}

void resetCalibrationNVS() {
  prefs.begin(NVS_NAMESPACE, false);
  prefs.clear();
  prefs.end();
  calibrationFactor = DEFAULT_CALIBRATION_FACT;
  tareOffset = 0L;
  scale.set_scale(calibrationFactor);
  if (scale.is_ready()) {
    scale.tare(10);
    tareOffset = scale.get_offset();
  }
  Serial.println("[NVS] Calibration cleared and reset to defaults.");
}

// ---------------------- FILTER HELPERS ----------------------
float computeMedian5(const float* arr, int count) {
  float tmp[MEDIAN_WIN];
  for (int i = 0; i < count; i++) tmp[i] = arr[i];
  for (int i = 0; i < count - 1; i++) {
    for (int j = i + 1; j < count; j++) {
      if (tmp[j] < tmp[i]) {
        float t = tmp[i];
        tmp[i] = tmp[j];
        tmp[j] = t;
      }
    }
  }
  return tmp[count / 2];
}

void computeMeanAndStd(const float* arr, int count, float& meanOut, float& stdOut) {
  if (count <= 0) {
    meanOut = 0.0f;
    stdOut  = 0.0f;
    return;
  }
  float sum = 0.0f;
  for (int i = 0; i < count; i++) sum += arr[i];
  meanOut = sum / count;

  if (count < 2) {
    stdOut = 0.0f;
    return;
  }
  float varSum = 0.0f;
  for (int i = 0; i < count; i++) {
    float d = arr[i] - meanOut;
    varSum += d * d;
  }
  stdOut = sqrtf(varSum / count);
}

// ---------------------- CONNECTIVITY ----------------------
void connectWiFi() {
  if (WiFi.status() == WL_CONNECTED) return;
  Serial.printf("[WiFi] Connecting to %s...\n", WIFI_SSID);
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  unsigned long startAttempt = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - startAttempt < 8000) {
    delay(250);
    Serial.print(".");
  }
  if (WiFi.status() == WL_CONNECTED) {
    Serial.printf("\n[WiFi] Connected! IP: %s\n", WiFi.localIP().toString().c_str());
  } else {
    Serial.println("\n[WiFi] Offline mode (Serial JSON/CSV output stays active).");
  }
}

void connectMQTT() {
  if (WiFi.status() != WL_CONNECTED || mqttClient.connected()) return;
  String clientId = String("ESP32_SmartShelf_") + SHELF_ID;
  if (mqttClient.connect(clientId.c_str())) {
    Serial.printf("[MQTT] Connected to %s:%d\n", MQTT_BROKER, MQTT_PORT);
  }
}

// ---------------------- SERIAL CALIBRATION & CONTROL ----------------------
void printSerialHelp() {
  Serial.println("[HELP] Commands: t (tare+save) | c <grams> (calibrate+save) | csv | json | s (status) | r (reset NVS)");
}

void handleSerialCommands(float currentRawGrams) {
  if (!Serial.available()) return;
  String line = Serial.readStringUntil('\n');
  line.trim();
  if (line.length() == 0) return;

  if (line.equalsIgnoreCase("t")) {
    scale.tare(15);
    tareOffset = scale.get_offset();
    saveCalibrationToNVS();
    Serial.printf("[CALIB] Scale tared to 0.0g (tareOffset=%ld)\n", tareOffset);
  } else if (line.startsWith("c ") || line.startsWith("C ")) {
    float knownGrams = line.substring(2).toFloat();
    if (knownGrams > 1.0f && fabs(currentRawGrams) > 0.1f) {
      calibrationFactor = calibrationFactor * (currentRawGrams / knownGrams);
      scale.set_scale(calibrationFactor);
      tareOffset = scale.get_offset();
      saveCalibrationToNVS();
      Serial.printf("[CALIB] Updated calibrationFactor=%.4f for %.1fg reference & saved to NVS\n",
                    calibrationFactor, knownGrams);
    } else {
      Serial.println("[CALIB] Invalid reference mass or zero load reading.");
    }
  } else if (line.equalsIgnoreCase("csv")) {
    serialCsvMode = true;
    Serial.println("timestamp_ms,raw_grams,filtered_grams,std_grams,is_settled,sensor_online");
  } else if (line.equalsIgnoreCase("json")) {
    serialCsvMode = false;
    Serial.println("[STREAM] Switched Serial output to JSON mode.");
  } else if (line.equalsIgnoreCase("s")) {
    Serial.printf("[STATUS] calibrationFactor=%.4f, tareOffset=%ld, mode=%s\n",
                  calibrationFactor, tareOffset, serialCsvMode ? "CSV" : "JSON");
  } else if (line.equalsIgnoreCase("r")) {
    resetCalibrationNVS();
  } else if (line.equalsIgnoreCase("h") || line.equalsIgnoreCase("help")) {
    printSerialHelp();
  }
}

// ---------------------- ARDUINO LIFECYCLE ----------------------
void setup() {
  Serial.begin(115200);
  delay(300);
  Serial.println("\n=== AIoT Smart Shelf ESP32 + HX711 Node (BOM v1 / NVS Enabled) ===");

  loadCalibrationFromNVS();

  scale.begin(PIN_HX711_DOUT, PIN_HX711_SCK);
  scale.set_scale(calibrationFactor);
  delay(200);
  if (scale.is_ready()) {
    if (tareOffset != 0L) {
      scale.set_offset(tareOffset);
      Serial.println("[HX711] Restored saved NVS tareOffset.");
    } else {
      scale.tare(10);
      tareOffset = scale.get_offset();
      saveCalibrationToNVS();
      Serial.println("[HX711] Sensor initialized, tared, and saved to NVS.");
    }
  } else {
    Serial.println("[HX711] WARNING: HX711 not detected. Check DOUT=16, SCK=4 wiring.");
  }

  printSerialHelp();
  connectWiFi();
  mqttClient.setServer(MQTT_BROKER, MQTT_PORT);
}

void loop() {
  if (WiFi.status() == WL_CONNECTED && !mqttClient.connected()) {
    connectMQTT();
  }
  mqttClient.loop();

  unsigned long now = millis();
  if (now - lastSampleTimeMs < SAMPLE_INTERVAL_MS) return;
  lastSampleTimeMs = now;

  bool sensorOnline = scale.wait_ready_timeout(80);
  float rawGrams = 0.0f;
  if (sensorOnline) {
    rawGrams = scale.get_units(1);
  }

  handleSerialCommands(rawGrams);

  // Stage 1: Median Filter (5 samples)
  rawBuf[rawIdx] = rawGrams;
  rawIdx = (rawIdx + 1) % MEDIAN_WIN;
  if (sampleCount < MEDIAN_WIN) sampleCount++;

  float medVal = computeMedian5(rawBuf, sampleCount);

  // Stage 2: Moving Average + Rolling Std (5 samples)
  medBuf[medIdx] = medVal;
  medIdx = (medIdx + 1) % MEAN_WIN;
  int activeMeanCount = (sampleCount < MEAN_WIN) ? sampleCount : MEAN_WIN;

  float filteredGrams = 0.0f;
  float stdGrams      = 0.0f;
  computeMeanAndStd(medBuf, activeMeanCount, filteredGrams, stdGrams);

  // Stage 3: Settling State Machine
  if (activeMeanCount >= 2 && stdGrams <= SETTLE_STD_THRESHOLD_G) {
    settledStreak++;
  } else {
    settledStreak = 0;
  }
  bool isSettled = (settledStreak >= MIN_SETTLED_SAMPLES);

  // Continuous CSV stream when CSV mode is active (`S03-C2` & `S03-C3`)
  if (serialCsvMode) {
    Serial.printf("%lu,%.2f,%.2f,%.3f,%d,%d\n",
                  now, rawGrams, filteredGrams, stdGrams,
                  isSettled ? 1 : 0, sensorOnline ? 1 : 0);
  }

  // Event-driven + Heartbeat JSON publish trigger
  bool weightChanged = fabs(filteredGrams - lastPublishedGrams) >= EVENT_DELTA_THRESHOLD_G;
  bool settledTransition = (isSettled != lastPublishedSettled);
  bool heartbeatDue = (now - lastPublishTimeMs) >= HEARTBEAT_INTERVAL_MS;

  if (weightChanged || settledTransition || heartbeatDue) {
    char payload[256];
    snprintf(
      payload,
      sizeof(payload),
      "{\"shelf_id\":\"%s\",\"raw_grams\":%.2f,\"filtered_grams\":%.2f,\"std_grams\":%.3f,\"is_settled\":%s,\"sensor_online\":%s}",
      SHELF_ID,
      rawGrams,
      filteredGrams,
      stdGrams,
      isSettled ? "true" : "false",
      sensorOnline ? "true" : "false"
    );

    if (!serialCsvMode) {
      Serial.println(payload);
    }
    if (mqttClient.connected()) {
      mqttClient.publish(MQTT_TOPIC, payload);
    }

    lastPublishedGrams = filteredGrams;
    lastPublishedSettled = isSettled;
    lastPublishTimeMs = now;
  }
}
