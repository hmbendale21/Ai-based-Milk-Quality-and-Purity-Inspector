"""Pretends to be the ESP32: posts sensor readings to the backend every few seconds.
Usage: python simulate_esp32.py [pure|water|urea|detergent|sugar|spoiled|mixed] [count]
This script creates synthetic demo records. A real ESP32 sends actual readings to POST /api/readings after POST /api/device/heartbeat."""
import sys, time, random, requests
URL = "http://127.0.0.1:8000/api/demo/readings"
def sample(kind):
    g = random.gauss
    r = dict(pH=g(6.70,.05), Temperature=g(8,2), EC=g(4.8,.2), Fat=g(4.0,.25), SNF=g(8.7,.15), Density=g(1.0295,.0008), Turbidity=g(2400,100))
    r["TDS"] = r["EC"]*500 + g(0,40)
    if kind == "water":
        f = random.uniform(.72,.9)
        for k in ("Fat","SNF","EC","TDS","Turbidity"): r[k]*=f
        r["Density"] = 1+(r["Density"]-1)*f
    elif kind == "urea": r["pH"]+=.4; r["EC"]+=.5; r["TDS"]+=280; r["SNF"]+=.4
    elif kind == "detergent": r["pH"]+=.9; r["EC"]+=.6; r["TDS"]+=320; r["Turbidity"]-=350
    elif kind == "sugar": r["Density"]+=.004; r["SNF"]+=1.0; r["Turbidity"]+=300; r["EC"]-=.3; r["TDS"]-=150
    elif kind == "spoiled": r["pH"]-=.7; r["Temperature"]=random.uniform(20,32); r["EC"]+=.4; r["TDS"]+=200; r["Turbidity"]+=200
    return {k: round(v, 4 if k=="Density" else 2) for k, v in r.items()}
if __name__ == "__main__":
    kind = sys.argv[1] if len(sys.argv) > 1 else "mixed"; n = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    for _ in range(n):
        k = random.choice(["pure","pure","water","urea","detergent","sugar","spoiled"]) if kind == "mixed" else kind
        res = requests.post(URL, json=sample(k)).json()
        print(f"[{k:9}] grade={res['grade']:6} adulteration={res['adulteration_risk']:.2f} MQI={res['mqi']:5.1f} fresh={res['fresh_label']}")
        time.sleep(2)
