// HastaVaani glove firmware (ESP32 + 5 flex sensors + MPU6050)
// Prints one CSV line at ~50 Hz:  t_ms,f1,f2,f3,f4,f5,ax,ay,az,gx,gy,gz
//   f1..f5 : raw ADC values (0-4095)     ax,ay,az : g      gx,gy,gz : deg/s
//
// Wiring
//   Flex sensor i: 3.3V -- flex -- ADC pin -- 10k resistor -- GND   (voltage divider)
//   ADC pins used (ADC1, safe with Wi-Fi/BLE): 32, 33, 34, 35, 36
//   MPU6050: VCC 3.3V, GND, SDA -> GPIO21, SCL -> GPIO22

#include <Wire.h>

const int FLEX_PINS[5] = {32, 33, 34, 35, 36};
const int MPU_ADDR = 0x68;

void setup() {
  Serial.begin(115200);
  Wire.begin(21, 22);
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x6B);          // power management register
  Wire.write(0);             // wake the sensor up
  Wire.endTransmission(true);
  analogReadResolution(12);
}

void loop() {
  int f[5];
  for (int i = 0; i < 5; i++) f[i] = analogRead(FLEX_PINS[i]);

  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);          // first accelerometer register
  Wire.endTransmission(false);
  Wire.requestFrom(MPU_ADDR, 14, true);
  int16_t ax = Wire.read() << 8 | Wire.read();
  int16_t ay = Wire.read() << 8 | Wire.read();
  int16_t az = Wire.read() << 8 | Wire.read();
  Wire.read(); Wire.read();  // skip temperature
  int16_t gx = Wire.read() << 8 | Wire.read();
  int16_t gy = Wire.read() << 8 | Wire.read();
  int16_t gz = Wire.read() << 8 | Wire.read();

  Serial.print(millis());
  for (int i = 0; i < 5; i++) { Serial.print(','); Serial.print(f[i]); }
  Serial.print(','); Serial.print(ax / 16384.0, 3);
  Serial.print(','); Serial.print(ay / 16384.0, 3);
  Serial.print(','); Serial.print(az / 16384.0, 3);
  Serial.print(','); Serial.print(gx / 131.0, 2);
  Serial.print(','); Serial.print(gy / 131.0, 2);
  Serial.print(','); Serial.println(gz / 131.0, 2);
  delay(20);                 // ~50 Hz
}
