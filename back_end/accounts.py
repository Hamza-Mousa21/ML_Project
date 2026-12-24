"""Local demonstration accounts with server-side role checks."""
import hashlib, hmac, secrets, sqlite3, time, os
from pathlib import Path
from fastapi import HTTPException, Request
from pydantic import BaseModel, Field

DB = Path(__file__).parent / "storage" / "accounts.sqlite3"
def connect():
    c=sqlite3.connect(DB)
    c.row_factory=sqlite3.Row
    c.execute("PRAGMA foreign_keys=ON")
    return c

def password_hash(password,salt):
    return hashlib.pbkdf2_hmac("sha256",password.encode(),bytes.fromhex(salt),240000).hex()

def initialize():
    DB.parent.mkdir(exist_ok=True)
    with connect() as c:
        c.executescript("CREATE TABLE IF NOT EXISTS users(email TEXT PRIMARY KEY,name TEXT NOT NULL,salt TEXT NOT NULL,password TEXT NOT NULL,role TEXT NOT NULL,hotel_id TEXT); CREATE TABLE IF NOT EXISTS sessions(token TEXT PRIMARY KEY,email TEXT NOT NULL REFERENCES users(email),expires REAL NOT NULL);")
        # Local-only demonstration credentials. Override before the first run.
        password=os.environ.get("STAYSENSE_DEMO_PASSWORD","StaySenseDemo!2026")
        for email,name,role,hotel in [("admin@staysense.example","StaySense AI Admin","admin",None),("partner@staysense.example","Grand Aurelia Manager","partner","h01")]:
            salt=secrets.token_hex(16)
            if not c.execute("SELECT 1 FROM users WHERE email=?",(email,)).fetchone():
                c.execute("INSERT INTO users VALUES(?,?,?,?,?,?)",(email,name,salt,password_hash(password,salt),role,hotel))

class Login(BaseModel):
    email:str=Field(min_length=3,max_length=254)
    password:str=Field(min_length=8,max_length=128)

class Register(Login):
    name:str=Field(min_length=2,max_length=100)

def public(row):
    return {k:row[k] for k in ("email","name","role","hotel_id")}

def register(data):
    email=data.email.strip().lower()
    if "@" not in email or "." not in email.split("@")[-1]:
        raise HTTPException(422,"Enter a valid email address.")
    salt=secrets.token_hex(16)
    with connect() as c:
        try:c.execute("INSERT INTO users VALUES(?,?,?,?,?,?)",(email,data.name.strip(),salt,password_hash(data.password,salt),"customer",None))
        except sqlite3.IntegrityError:raise HTTPException(409,"Account already exists.")
    return login(data)

def login(data):
    with connect() as c:
        u=c.execute("SELECT * FROM users WHERE email=?",(data.email.strip().lower(),)).fetchone()
        if not u or not hmac.compare_digest(u["password"],password_hash(data.password,u["salt"])):
            raise HTTPException(401,"Incorrect email or password.")
        token=secrets.token_urlsafe(32)
        c.execute("DELETE FROM sessions WHERE expires<=?",(time.time(),))
        c.execute("INSERT INTO sessions VALUES(?,?,?)",(hashlib.sha256(token.encode()).hexdigest(),u["email"],time.time()+43200))
        return {"token":token,"user":public(u)}

def current(request:Request,roles=None):
    header=request.headers.get("Authorization","")
    if not header.startswith("Bearer "):raise HTTPException(401,"Sign in first.")
    digest=hashlib.sha256(header[7:].encode()).hexdigest()
    with connect() as c:
        u=c.execute("SELECT users.* FROM users JOIN sessions ON users.email=sessions.email WHERE token=? AND expires>?",(digest,time.time())).fetchone()
    if not u:raise HTTPException(401,"Session expired. Sign in again.")
    if roles and u["role"] not in roles:raise HTTPException(403,"Access denied.")
    return public(u)

def logout(request):
    current(request)
    with connect() as c:c.execute("DELETE FROM sessions WHERE token=?",(hashlib.sha256(request.headers["Authorization"][7:].encode()).hexdigest(),))
