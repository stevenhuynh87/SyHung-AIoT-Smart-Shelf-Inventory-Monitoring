#include <HX711.h>

// Dùng chung xung nhịp SCK tại chân D4
const int PIN_SCK = 4;

// Tách riêng chân dữ liệu DOUT cho 2 ô kệ
const int PIN_DOUT_1 = 0; // D0 - Loadcell 1 (U1)
const int PIN_DOUT_2 = 2; // D2 - Loadcell 2 (U2)

HX711 scale1;
HX711 scale2;

void setup() {
  Serial.begin(9600);
  delay(200);
  
  scale1.begin(PIN_DOUT_1, PIN_SCK);
  scale2.begin(2, 5);
  
  Serial.println("--- MO PHONG 2 LOADCELL (AIOT SMART SHELF) ---");
}

void loop() {
  float g1 = 0, g2 = 0;

  if (scale1.is_ready()) {
    g1 = scale1.read() / 420.5;
  }
  if (scale2.is_ready()) {
    g2 = scale2.read() / 420.5;
  }

  Serial.print("Slot 1: ");
  Serial.print(g1, 1);
  Serial.print(" g  |  Slot 2: ");
  Serial.print(g2, 1);
  Serial.println(" g");

  delay(500);
}
