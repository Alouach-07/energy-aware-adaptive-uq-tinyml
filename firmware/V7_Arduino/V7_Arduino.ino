#include "adaptive_uq.h"
// Send preprocessed signed INT8 feature vectors over serial.
// A high pulse on pin 7 spans each on-device inference (optional external measurement).
const uint8_t BENCH_PIN=7;
const uint16_t PAYLOAD=2+4+2+INPUT_DIM;
static uint8_t packet[PAYLOAD+2];

static uint16_t crc16(const uint8_t *p,uint16_t n) {
    uint16_t crc=0xffff;
    for(uint16_t i=0;i<n;i++) {
        crc^=(uint16_t)p[i]<<8;
        for(uint8_t j=0;j<8;j++) crc=(crc&0x8000)?(uint16_t)((crc<<1)^0x1021):(uint16_t)(crc<<1);
    }
    return crc;
}
static uint16_t read_le16(const uint8_t *p) {return (uint16_t)p[0]|((uint16_t)p[1]<<8);}
static uint32_t read_le32(const uint8_t *p) {return (uint32_t)p[0]|((uint32_t)p[1]<<8)|((uint32_t)p[2]<<16)|((uint32_t)p[3]<<24);}
static void benchmark(uint16_t id,uint32_t seed,uint16_t cap,uint8_t adaptive) {
    UQResult r;
    digitalWrite(BENCH_PIN,HIGH);
    unsigned long begin=micros();
    uq_run((const int8_t*)(packet+8),cap,adaptive,seed,&r);
    unsigned long elapsed=micros()-begin;
    digitalWrite(BENCH_PIN,LOW);
    Serial.print(F("RESULT,"));Serial.print(id);Serial.print(',');
    Serial.print(adaptive?F("adaptive"):F("fixed"));Serial.print(',');
    Serial.print(r.passes);Serial.print(',');Serial.print(r.disagreements);Serial.print(',');
    Serial.print(r.certified);Serial.print(',');Serial.print(r.prediction);Serial.print(',');Serial.println(elapsed);
    Serial.flush();
}
void setup() {
    pinMode(BENCH_PIN,OUTPUT);digitalWrite(BENCH_PIN,LOW);
    Serial.begin(115200);Serial.setTimeout(2000);
    Serial.println(F("READY_V7"));
}
void loop() {
    if(!Serial.available()) return;
    if(Serial.read()!='U') return;
    if(Serial.readBytes((char*)packet,1)!=1 || packet[0]!='Q') return;
    if(Serial.readBytes((char*)packet,PAYLOAD+2)!=PAYLOAD+2) {Serial.println(F("ERR,timeout"));return;}
    if(crc16(packet,PAYLOAD)!=read_le16(packet+PAYLOAD)) {Serial.println(F("ERR,crc"));return;}
    uint16_t id=read_le16(packet),cap=read_le16(packet+6);
    uint32_t seed=read_le32(packet+2);
    if(cap<8 || cap>256 || cap%8) {Serial.println(F("ERR,cap"));return;}
    // Alternate execution order while preserving identical RNG seeds.
    benchmark(id,seed,cap,(uint8_t)(id&1));
    benchmark(id,seed,cap,(uint8_t)(1-(id&1)));
}

