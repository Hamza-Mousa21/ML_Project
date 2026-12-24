from __future__ import annotations

import json
import os
import uuid
from io import BytesIO
from urllib.request import Request, urlopen
from datetime import date, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Depends
from fastapi.responses import JSONResponse
from threading import RLock
from . import accounts, ml_service as ml
from src import common
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "notebooks" / "models" / "saved_models" / "xgboost_class_weight.joblib"
RESULT_PATH = ROOT / "notebooks" / "models" / "results" / "xgboost_class_weight.json"
TRAIN_DATA_URL = "local official training split"
DATA_LOCK=RLock()
STORAGE = Path(__file__).resolve().parent / "storage"
BOOKINGS_FILE = STORAGE / "bookings.json"
PREDICTIONS_FILE = STORAGE / "predictions.json"
STORAGE.mkdir(exist_ok=True)

app = FastAPI(title="StaySense AI API", version="1.0.0", description="Hotel booking experience and cancellation-risk intelligence")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL = None
MODEL_ERROR = None
MODEL_RESULTS: dict[str, Any] = {}
TRAIN_SUMMARY: dict[str, Any] = {}

HOTELS = [
    {"id": "h01", "name": "The Grand Aurelia", "location": "Coastal Escape · Mediterranean", "city": "Coastline", "rating": 4.9, "reviews": 328, "price": 245, "type": "Resort", "tag": "Editor's choice", "image": "https://images.unsplash.com/photo-1566073771259-6a8506099945?w=1200&q=85", "description": "A serene hideaway where warm hospitality meets effortless luxury, with tranquil pools and beautifully appointed suites.", "amenities": ["Infinity pool", "Spa & wellness", "Fine dining", "Free Wi-Fi", "Airport transfer"]},
    {"id": "h02", "name": "Maison Solenne", "location": "Old Town · City Centre", "city": "Old Town", "rating": 4.8, "reviews": 214, "price": 189, "type": "City Hotel", "tag": "Design stay", "image": "https://images.unsplash.com/photo-1611892440504-42a792e24d32?w=1200&q=85", "description": "A boutique city retreat with thoughtful details, elegant rooms and the best of the city just outside your door.", "amenities": ["Restaurant", "Concierge", "Gym", "Free Wi-Fi", "Room service"]},
    {"id": "h03", "name": "Azure Bay Retreat", "location": "Private Bay · Seafront", "city": "Azure Bay", "rating": 4.9, "reviews": 486, "price": 315, "type": "Resort", "tag": "Ocean view", "image": "https://images.unsplash.com/photo-1571896349842-33c89424de2d?w=1200&q=85", "description": "Wake up to open water, spend slow afternoons by the pool and unwind in spacious suites inspired by the coast.", "amenities": ["Beach access", "Infinity pool", "Spa", "Restaurant", "Kids club"]},
    {"id": "h04", "name": "The Linden House", "location": "Garden District · Boutique", "city": "Garden District", "rating": 4.7, "reviews": 176, "price": 165, "type": "Boutique", "tag": "Guest favourite", "image": "https://images.unsplash.com/photo-1564501049412-61c2a3083791?w=1200&q=85", "description": "An intimate boutique address with calm interiors, personal service and a welcoming neighbourhood atmosphere.", "amenities": ["Garden terrace", "Breakfast", "Free Wi-Fi", "Parking", "Cafe"]},
    {"id": "h05", "name": "Noir Palace Hotel", "location": "Skyline Quarter · Downtown", "city": "Downtown", "rating": 4.8, "reviews": 291, "price": 225, "type": "City Hotel", "tag": "Urban luxury", "image": "https://images.unsplash.com/photo-1542314831-068cd1dbfeeb?w=1200&q=85", "description": "A sophisticated urban escape with dramatic interiors, a rooftop lounge and polished service.", "amenities": ["Rooftop lounge", "Fine dining", "Gym", "Valet parking", "Business centre"]},
    {"id": "h06", "name": "Cedar & Stone Resort", "location": "Mountain Valley · Nature", "city": "Mountain Valley", "rating": 4.8, "reviews": 203, "price": 278, "type": "Resort", "tag": "Wellness escape", "image": "https://images.unsplash.com/photo-1445019980597-93fa8acb246c?w=1200&q=85", "description": "A restorative retreat framed by nature, with warm materials, quiet corners and restorative experiences.", "amenities": ["Wellness spa", "Indoor pool", "Restaurant", "Nature trails", "Fireplace"]},
    {"id": "h07", "name": "Villa Élan", "location": "Private Hills · Mediterranean", "city": "Private Hills", "rating": 4.9, "reviews": 192, "price": 335, "type": "Villa", "tag": "Private villa", "image": "https://images.unsplash.com/photo-1600607687939-ce8a6c25118c?w=1400&q=85", "description": "A design-led private villa with generous indoor-outdoor living, warm natural textures and quiet views.", "amenities": ["Private pool", "Garden terrace", "Chef service", "Free Wi-Fi", "Private parking"]},
    {"id": "h08", "name": "The Pearl Residence", "location": "Palm Coast · Seafront", "city": "Palm Coast", "rating": 4.8, "reviews": 267, "price": 295, "type": "Resort", "tag": "Beachfront", "image": "https://images.unsplash.com/photo-1575429198097-0414ec08e8cd?w=1400&q=85", "description": "A relaxed coastal residence with sunlit suites, a generous pool deck and direct access to the shoreline.", "amenities": ["Beach access", "Outdoor pool", "Restaurant", "Family rooms", "Spa"]},
    {"id": "h09", "name": "Atelier Grand Suites", "location": "Arts Quarter · City Centre", "city": "Arts Quarter", "rating": 4.7, "reviews": 154, "price": 205, "type": "Boutique", "tag": "New favourite", "image": "https://images.unsplash.com/photo-1590490360182-c33d57733427?w=1400&q=85", "description": "A calm urban sanctuary pairing contemporary suites with thoughtful service and a walkable city location.", "amenities": ["Luxury suites", "Breakfast", "Concierge", "Gym", "Free Wi-Fi"]},
    {"id": "h10", "name": "Maison Lumière", "location": "Historic Quarter · Old Town", "city": "Historic Quarter", "rating": 4.9, "reviews": 221, "price": 255, "type": "Boutique", "tag": "Heritage charm", "image": "https://images.unsplash.com/photo-1564078516393-cf04bd966897?w=1400&q=85", "description": "A characterful boutique stay with a welcoming lobby, curated interiors and a sense of place in every detail.", "amenities": ["Heritage interiors", "Fine dining", "Room service", "Courtyard", "Concierge"]},
    {"id": "h11", "name": "Solara Beach Club", "location": "Golden Shore · Island", "city": "Golden Shore", "rating": 4.8, "reviews": 309, "price": 320, "type": "Resort", "tag": "Island escape", "image": "https://images.unsplash.com/photo-1510414842594-a61c69b5ae57?w=1400&q=85", "description": "A sunlit island retreat for slow mornings, long beach walks and memorable evenings by the water.", "amenities": ["Private beach", "Pool", "Water activities", "Spa", "Beach dining"]},
]


def read_json(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []


def write_json(path: Path, data: list[dict[str, Any]]) -> None:
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    os.replace(temp,path)


@app.on_event("startup")
def load_resources() -> None:
    global MODEL, MODEL_ERROR, MODEL_RESULTS, TRAIN_SUMMARY
    MODEL = None; MODEL_ERROR = None; MODEL_RESULTS = {}
    try:
        if MODEL_PATH.exists():
            ml.official()
            MODEL = ml.load_saved("xgboost")
            if not hasattr(MODEL,"predict_proba"):
                raise ValueError("Booking risk model must provide probabilities")
        else:
            MODEL_ERROR = f"Model file not found: {MODEL_PATH}"
    except Exception as exc:
        MODEL = None
        MODEL_ERROR = str(exc)
    if RESULT_PATH.exists():
        MODEL_RESULTS = json.loads(RESULT_PATH.read_text(encoding="utf-8"))
    accounts.initialize()
    try:
        if common.file_fingerprint(common.TRAIN_DATA)!=common.CHECKSUMS["train.csv"]:
            raise ValueError("Official train.csv fingerprint mismatch")
        df=common.read_data(common.TRAIN_FE_DATA)
        if common.file_fingerprint(common.TRAIN_FE_DATA)!="7f6a1b79ad65141703ccb97447c4b317":
            raise ValueError("Engineered training fingerprint mismatch")
        total = int(len(df))
        canceled = int(df["is_canceled"].sum())
        TRAIN_SUMMARY = {
            "total_bookings": total,
            "canceled_bookings": canceled,
            "active_bookings": total - canceled,
            "cancellation_rate": round(canceled / total * 100, 1) if total else 0,
            "data_source": "Official train_fe.csv",
            "market_segments": df.groupby("market_segment")["is_canceled"].agg(["size","mean"]).reset_index().to_dict("records"),
            "monthly": df.groupby("arrival_date_month")["is_canceled"].mean().mul(100).round(1).to_dict(),
            "hotel_types": df.groupby("hotel")["is_canceled"].mean().mul(100).round(1).to_dict(),
            "deposit_types": df.groupby("deposit_type")["is_canceled"].mean().mul(100).round(1).to_dict(),
        }
    except Exception as exc:
        TRAIN_SUMMARY = {"data_source": "Official dataset unavailable", "data_error": str(exc)}


class BookingInput(BaseModel):
    guest_name: str = Field(min_length=2, max_length=100)
    email: str
    hotel_id: str
    check_in: date
    check_out: date
    adults: int = Field(ge=1, le=10)
    children: int = Field(default=0, ge=0, le=8)
    rooms: int = Field(default=1, ge=1, le=5)
    phone: str = ""
    special_note: str = ""
    deposit_type: str = "No Deposit"
    market_segment: str = "Direct"
    country: str = "PRT"
    adr: float = Field(default=145, ge=0, le=5000)
    payment_method: str = "demo_card"


class PredictionInput(BaseModel):
    hotel: str = "City Hotel"
    arrival_date: date
    lead_time: int = Field(ge=0, le=2000)
    total_nights: int = Field(ge=1, le=365)
    total_guests: int = Field(ge=1, le=20)
    meal: str = "BB"
    country: str = "PRT"
    market_segment: str = "Online TA"
    distribution_channel: str = "TA/TO"
    is_repeated_guest: int = Field(default=0, ge=0, le=1)
    previous_cancellations: int = Field(default=0, ge=0)
    previous_bookings_not_canceled: int = Field(default=0, ge=0)
    reserved_room_type: str = "A"
    deposit_type: str = "No Deposit"
    agent: str = "No agent"
    company: str = "No company"
    customer_type: str = "Transient"
    adr: float = Field(default=120, ge=0, le=5000)


def engineer_payload(payload: dict[str, Any]) -> pd.DataFrame:
    arrival = payload["arrival_date"]
    if isinstance(arrival, str):
        arrival = date.fromisoformat(arrival)
    lead_time = int(payload.get("lead_time", 0))
    if lead_time <= 7:
        lead_group = "0-7"
    elif lead_time <= 30:
        lead_group = "8-30"
    elif lead_time <= 90:
        lead_group = "31-90"
    elif lead_time <= 180:
        lead_group = "91-180"
    else:
        lead_group = "180+"
    row = {
        "hotel": payload.get("hotel", "City Hotel"),
        "arrival_date_year": arrival.year,
        "arrival_date_month": arrival.strftime("%B"),
        "arrival_date_week_number": int(arrival.isocalendar().week),
        "arrival_date_day_of_month": arrival.day,
        "meal": payload.get("meal", "BB"),
        "country": payload.get("country", "PRT"),
        "market_segment": payload.get("market_segment", "Direct"),
        "distribution_channel": payload.get("distribution_channel", "Direct"),
        "is_repeated_guest": int(payload.get("is_repeated_guest", 0)),
        "previous_cancellations": int(payload.get("previous_cancellations", 0)),
        "previous_bookings_not_canceled": int(payload.get("previous_bookings_not_canceled", 0)),
        "reserved_room_type": payload.get("reserved_room_type", "A"),
        "deposit_type": payload.get("deposit_type", "No Deposit"),
        "agent": str(payload.get("agent", "No agent")),
        "company": str(payload.get("company", "No company")),
        "customer_type": payload.get("customer_type", "Transient"),
        "adr": float(payload.get("adr", 120)),
        "total_nights": int(payload.get("total_nights", 1)),
        "total_guests": int(payload.get("total_guests", 1)),
        "lead_time_group": lead_group,
    }
    expected = list(getattr(MODEL, "feature_names_in_", row.keys())) if MODEL is not None else list(row.keys())
    return pd.DataFrame([{name: row[name] for name in expected}])


def run_prediction(payload: dict[str, Any]) -> dict[str, Any]:
    if MODEL is None:
        raise HTTPException(status_code=503, detail=f"Prediction model is unavailable: {MODEL_ERROR or 'not loaded'}")
    features = engineer_payload(payload)
    probability = float(ml.probability(MODEL,features)[0])
    predicted = int(MODEL.predict(features)[0])
    risk = "High" if probability >= 0.7 else "Moderate" if probability >= 0.4 else "Low"
    return {
        "prediction": "Likely to cancel" if predicted else "Likely to be completed",
        "is_canceled": predicted,
        "cancellation_probability": round(probability, 4),
        "probability_percent": round(probability * 100, 1),
        "risk_level": risk,
        "model": "XGBoost · Class-weighted",
        "threshold": 0.5,
    }


@app.get("/api/health")
def health():
    return {"status": "ok", "model_loaded": MODEL is not None, "model_name": "xgboost_class_weight", "model_error": MODEL_ERROR}


@app.get("/api/hotels")
def hotels():
    return HOTELS


@app.get("/api/hotels/{hotel_id}")
def hotel_detail(hotel_id: str):
    hotel = next((h for h in HOTELS if h["id"] == hotel_id), None)
    if not hotel:
        raise HTTPException(status_code=404, detail="Hotel not found")
    return hotel


def customer(request:Request): return accounts.current(request,["customer"])
def admin(request:Request): return accounts.current(request,["admin"])
def partner(request:Request): return accounts.current(request,["partner"])

@app.post("/api/auth/register")
def register(data:accounts.Register): return accounts.register(data)

@app.post("/api/auth/login")
def login(data:accounts.Login): return accounts.login(data)

@app.get("/api/auth/me")
def me(request:Request): return accounts.current(request)

@app.post("/api/auth/logout")
def logout(request:Request): accounts.logout(request); return {"ok":True}

@app.middleware("http")
async def protect(request:Request,call_next):
    if request.url.path.startswith("/api/admin/") or request.url.path in ("/api/predict",):
        try: accounts.current(request,["admin"])
        except HTTPException as e: return JSONResponse({"detail":e.detail},status_code=e.status_code)
    return await call_next(request)

def public_booking(b):
    return {k:v for k,v in b.items() if k not in ("prediction","prediction_error","actions","prediction_input")}

def booking_prediction(b,hotel):
    payload={
        "hotel":"Resort Hotel" if hotel["type"]=="Resort" else "City Hotel",
        "arrival_date":b["check_in"],"lead_time":max(0,(date.fromisoformat(b["check_in"])-date.today()).days),
        "total_nights":b["nights"],"total_guests":b["adults"]+b["children"],
        "market_segment":"Direct","distribution_channel":"Direct","deposit_type":b["deposit_type"],
        "adr":b["nightly_rate"],"country":b.get("country","Unknown")
    }
    b["prediction_input"]=payload
    try: b["prediction"]=run_prediction(payload); b.pop("prediction_error",None)
    except Exception as e: b.pop("prediction",None); b["prediction_error"]=str(e)

def recalc(b,hotel):
    start,end=date.fromisoformat(b["check_in"]),date.fromisoformat(b["check_out"])
    if start<date.today() or not 1<=(end-start).days<=365:raise HTTPException(422,"Choose a future stay of 1–365 nights.")
    b["nights"]=(end-start).days
    b["nightly_rate"]=hotel["price"]
    b["subtotal"]=round(hotel["price"]*b["rooms"]*b["nights"],2)
    b["tax"]=round(b["subtotal"]*.10,2)
    b["total_price"]=round(b["subtotal"]+b["tax"],2)
    booking_prediction(b,hotel)

def audit(user,action,ref):
    rows=read_json(STORAGE/"audit.json")
    rows.insert(0,{"actor":user["email"],"action":action,"reference":ref,"at":datetime.utcnow().isoformat()})
    write_json(STORAGE/"audit.json",rows[:1000])

def update_history(b):
    rows=[p for p in read_json(PREDICTIONS_FILE) if p.get("id")!=b["id"]]
    if b.get("prediction"):
        rows.insert(0,{"id":b["id"],"hotel":b["hotel"],"guest_name":b["guest_name"],"created_at":datetime.utcnow().isoformat(),**b["prediction"]})
    write_json(PREDICTIONS_FILE,rows)

@app.post("/api/bookings")
def create_booking(data:BookingInput,user=Depends(customer)):
    hotel=hotel_detail(data.hotel_id)
    if data.deposit_type not in ("No Deposit","Non Refund","Refundable") or data.payment_method!="demo_card":raise HTTPException(422,"Invalid demo payment or deposit policy.")
    b={"id":f"SW-{uuid.uuid4().hex[:8].upper()}","guest_name":data.guest_name,
       "email":user["email"],"phone":data.phone,"hotel":hotel["name"],"hotel_id":hotel["id"],"hotel_image":hotel["image"],
       "check_in":data.check_in.isoformat(),"check_out":data.check_out.isoformat(),"adults":data.adults,"children":data.children,"rooms":data.rooms,
       "deposit_type":data.deposit_type,"country":data.country,"status":"Confirmed · Demo","payment_status":"Simulated — no money collected",
       "created_at":datetime.utcnow().isoformat()}
    with DATA_LOCK:
        recalc(b,hotel)
        rows=read_json(BOOKINGS_FILE); rows.insert(0,b);write_json(BOOKINGS_FILE,rows)
        update_history(b);audit(user,"Created demo booking",b["id"])
    return public_booking(b)

@app.get("/api/bookings")
def list_bookings(user=Depends(customer)):
    return [public_booking(b) for b in read_json(BOOKINGS_FILE) if b.get("email")==user["email"]]

class StayChange(BaseModel):
    check_in:date
    check_out:date

@app.patch("/api/bookings/{ref}")
def change_booking(ref:str,data:StayChange,user=Depends(customer)):
    with DATA_LOCK:
        rows=read_json(BOOKINGS_FILE)
        b=next((x for x in rows if x["id"]==ref and x["email"]==user["email"]),None)
        if not b:raise HTTPException(404,"Booking not found.")
        if b["status"]=="Canceled" or date.fromisoformat(b["check_in"])<=date.today():raise HTTPException(409,"Booking cannot be modified.")
        if b.get("deposit_type")=="Non Refund":raise HTTPException(409,"Non-refundable demo bookings cannot be changed.")
        b.update(check_in=data.check_in.isoformat(),check_out=data.check_out.isoformat())
        recalc(b,hotel_detail(b["hotel_id"]));write_json(BOOKINGS_FILE,rows);update_history(b);audit(user,"Changed booking dates",ref)
        return public_booking(b)

@app.post("/api/bookings/{ref}/cancel")
def cancel_booking(ref:str,user=Depends(customer)):
    with DATA_LOCK:
        rows=read_json(BOOKINGS_FILE);b=next((x for x in rows if x["id"]==ref and x["email"]==user["email"]),None)
        if not b:raise HTTPException(404,"Booking not found.")
        if date.fromisoformat(b["check_in"])<=date.today():raise HTTPException(409,"Booking already started.")
        b["status"]="Canceled";b["demo_refund"]=0 if b.get("deposit_type")=="Non Refund" else b["total_price"]
        write_json(BOOKINGS_FILE,rows);audit(user,"Canceled demo booking",ref);return public_booking(b)

@app.get("/api/admin/bookings")
def admin_bookings(): return read_json(BOOKINGS_FILE)

@app.get("/api/admin/queue")
def queue():
    return sorted([b for b in read_json(BOOKINGS_FILE) if b.get("status")!="Canceled" and b.get("prediction",{}).get("risk_level")=="High"],key=lambda b:-b["prediction"]["cancellation_probability"])

class Action(BaseModel):
    action:str

@app.post("/api/admin/queue/{ref}")
def action(ref:str,data:Action,user=Depends(admin)):
    if data.action not in ("Reminder requested","Deposit requested","Call requested","Confirmed by staff"):raise HTTPException(422,"Unknown action.")
    with DATA_LOCK:
        rows=read_json(BOOKINGS_FILE);b=next((x for x in rows if x["id"]==ref),None)
        if not b or b["status"]=="Canceled":raise HTTPException(404,"Active booking not found.")
        b.setdefault("actions",[]).append({"action":data.action,"at":datetime.utcnow().isoformat()})
        write_json(BOOKINGS_FILE,rows);audit(user,data.action,ref);return b

@app.get("/api/admin/audit")
def audit_log():return read_json(STORAGE/"audit.json")

@app.get("/api/admin/revenue")
def revenue():
    rows=[b for b in read_json(BOOKINGS_FILE) if b.get("status")!="Canceled"]
    groups={}
    for b in rows:
        key=(b["hotel"],b["check_in"][:7]);r=groups.setdefault(key,{"hotel":key[0],"month":key[1],"bookings":0,"value":0,"risk_weighted_value":0,"scored":0})
        r["bookings"]+=1;r["value"]+=b["total_price"]
        if b.get("prediction"):
            r["scored"]+=1;r["risk_weighted_value"]+=b["total_price"]*b["prediction"]["cancellation_probability"]
    return list(groups.values())

@app.post("/api/admin/simulate")
def simulate(data:PredictionInput):
    return run_prediction(data.model_dump())

@app.get("/api/partner/dashboard")
def partner_dashboard(user=Depends(partner)):
    h=hotel_detail(user["hotel_id"]);rows=[public_booking(b) for b in read_json(BOOKINGS_FILE) if b.get("hotel_id")==h["id"]]
    return {"hotel":h,"reservations":rows,"active":sum(b["status"]!="Canceled" for b in rows),"booking_value":sum(b["total_price"] for b in rows if b["status"]!="Canceled")}

@app.post("/api/predict")
def predict(data: PredictionInput):
    result = run_prediction(data.model_dump())
    predictions = read_json(PREDICTIONS_FILE)
    predictions.insert(0, {"id": f"PR-{uuid.uuid4().hex[:8].upper()}", "created_at": datetime.utcnow().isoformat(), **data.model_dump(mode="json"), **result})
    write_json(PREDICTIONS_FILE, predictions)
    return result


@app.get("/api/admin/overview")
def admin_overview():
    bookings = read_json(BOOKINGS_FILE)
    predictions = read_json(PREDICTIONS_FILE)
    actual = MODEL_RESULTS.get("eval_results", {})
    return {
        **TRAIN_SUMMARY,
        "website_bookings": len(bookings),
        "website_predictions": len(predictions),
        "high_risk_predictions": sum(1 for p in predictions if p.get("risk_level") == "High"),
        "model_metrics": {k: actual.get(k) for k in ["accuracy", "precision", "recall", "f1", "f2", "roc_auc"]},
        "recent_bookings": bookings[:6],
        "recent_predictions": predictions[:8],
    }


@app.get("/api/admin/model")
def admin_model():
    return {**MODEL_RESULTS,"deployment":{"model":"XGBoost · Class-weighted","selection":"Highest recorded CV F1 among the selected team configurations as of 2026-12-24","threshold":0.5,"loaded":MODEL is not None}}


@app.get("/api/admin/predictions")
def admin_predictions():
    return read_json(PREDICTIONS_FILE)


@app.get("/api/admin/analytics")
def admin_analytics():
    return TRAIN_SUMMARY


@app.get("/api/admin/comparison")
def admin_comparison():
    rows = []
    for name in ml.MODELS:
        a=ml.archive(name)
        if not a: continue
        metrics=a["test"]
        rows.append({"name":a["label"],"key":name,
            **{k:metrics.get(k) for k in ["accuracy","precision","recall","f1","f2","roc_auc"]},
            "deployable_artifact":a["saved"],"cv_f1":a["cv"].get("f1",{}).get("mean"),
            "cv_f2":a["cv"].get("f2",{}).get("mean")})
    return sorted(rows,key=lambda r:r["cv_f1"] if r["cv_f1"] is not None else -1,reverse=True)

@app.exception_handler(ml.ServiceError)
async def ml_error(request,exc):return JSONResponse({"detail":str(exc)},status_code=exc.status)

@app.get("/api/admin/lab/datasets/{key}")
def lab_data(key:str):return ml.summary(key)

@app.post("/api/admin/lab/upload")
async def lab_upload(request:Request):
    raw=bytearray()
    async for block in request.stream():
        raw.extend(block)
        if len(raw)>ml.MAX_UPLOAD:raise HTTPException(413,"File exceeds 30 MB")
    from starlette.concurrency import run_in_threadpool
    return await run_in_threadpool(ml.upload_bytes,bytes(raw))

@app.get("/api/admin/lab/models/{key}")
def lab_catalog(key:str):return ml.catalog(key)

@app.post("/api/admin/lab/train/{key}/{model}")
def lab_train(key:str,model:str):return ml.start_train(key,model)

@app.get("/api/admin/lab/jobs/{job}")
def lab_job(job:str):return ml.job_status(job)

@app.get("/api/admin/lab/results/{key}/{model}")
def lab_result(key:str,model:str,source:str="auto"):return ml.detail(key,model,source)

@app.get("/api/admin/lab/importance/{key}/{model}")
def lab_importance(key:str,model:str,source:str="auto"):return ml.importance(key,model,source)

@app.post("/api/admin/lab/predict/{key}/{model}")
def lab_predict(key:str,model:str,body:dict):return ml.predict(key,model,body.get("features"),body.get("source","auto"))

@app.get("/api/admin/capacity")
def capacity(hotel_id:str,day:date,rooms:int=50,buffer:int=5):
    if not 1<=rooms<=10000 or not 0<=buffer<=rooms:raise HTTPException(422,"Invalid room capacity or buffer.")
    hotel_detail(hotel_id)
    active=[b for b in read_json(BOOKINGS_FILE) if b.get("hotel_id")==hotel_id and b.get("status")!="Canceled" and b["check_in"]<=day.isoformat()<b["check_out"]]
    booked=sum(b["rooms"] for b in active)
    scored=[b for b in active if b.get("prediction")]
    score_weighted=sum(b["rooms"]*b["prediction"]["cancellation_probability"] for b in scored)
    remaining=booked-score_weighted
    import math
    return {"booked":booked,"scored_bookings":len(scored),"total_bookings":len(active),"score_weighted_rooms":round(score_weighted,2),"scenario_remaining":round(remaining,2),"scenario_additional":max(0,math.floor(rooms-buffer-remaining)),"conservative_additional":max(0,rooms-buffer-booked)}
