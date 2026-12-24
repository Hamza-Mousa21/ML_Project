"""Integration smoke test. Isolates demo account and booking storage."""
from datetime import date,timedelta
from fastapi.testclient import TestClient
from back_end import main,accounts

def test_end_to_end(tmp_path,monkeypatch):
    monkeypatch.setattr(accounts,"DB",tmp_path/"accounts.sqlite3")
    monkeypatch.setattr(main,"STORAGE",tmp_path)
    monkeypatch.setattr(main,"BOOKINGS_FILE",tmp_path/"bookings.json")
    monkeypatch.setattr(main,"PREDICTIONS_FILE",tmp_path/"predictions.json")
    monkeypatch.setenv("STAYSENSE_DEMO_PASSWORD","TestingOnly!1234")
    with TestClient(main.app) as c:
        assert c.get("/api/health").json()["model_loaded"]
        assert c.get("/api/admin/overview").status_code==401
        def token(path,data):
            r=c.post(path,json=data);assert r.status_code==200,r.text
            return {"Authorization":"Bearer "+r.json()["token"]}
        a=token("/api/auth/login",{"email":"admin@staysense.example","password":"TestingOnly!1234"})
        u=token("/api/auth/register",{"email":"guest@example.com","name":"Guest Test","password":"TestingGuest!1234"})
        other=token("/api/auth/register",{"email":"other@example.com","name":"Other User","password":"TestingOther!1234"})
        p=token("/api/auth/login",{"email":"partner@staysense.example","password":"TestingOnly!1234"})
        assert c.get("/api/admin/overview",headers=u).status_code==403
        assert c.get("/api/admin/lab/models/official",headers=p).status_code==403
        assert c.get("/api/admin/lab/datasets/official",headers=a).json()["count"]==69916
        assert c.get("/api/admin/lab/results/official/naive_bayes",headers=a).status_code==200
        start=date.today()+timedelta(days=50)
        end=start+timedelta(days=2)
        b=c.post("/api/bookings",headers=u,json={"guest_name":"Guest Test","email":"other@example.com","hotel_id":"h01","check_in":str(start),"check_out":str(end),"adults":2,"rooms":1}).json()
        assert b["email"]=="guest@example.com"
        assert b["total_price"]==539.0 and "prediction" not in b
        assert c.get("/api/bookings",headers=other).json()==[]
        assert c.patch("/api/bookings/"+b["id"],headers=other,json={"check_in":str(start),"check_out":str(end)}).status_code==404
        assert c.get("/api/partner/dashboard",headers=p).json()["active"]==1
        assert c.get("/api/admin/bookings",headers=a).json()[0]["prediction"]["model"].startswith("XGBoost")
        assert c.get("/api/admin/capacity",headers=a,params={"hotel_id":"h01","day":str(start),"rooms":20,"buffer":2}).json()["booked"]==1
        assert c.patch("/api/bookings/"+b["id"],headers=u,json={"check_in":str(start),"check_out":str(end+timedelta(days=1))}).status_code==200
        assert c.post("/api/bookings/"+b["id"]+"/cancel",headers=u).json()["status"]=="Canceled"
        assert c.get("/api/admin/audit",headers=a).status_code==200
        assert c.post("/api/auth/logout",headers=u).status_code==200
        assert c.get("/api/bookings",headers=u).status_code==401
