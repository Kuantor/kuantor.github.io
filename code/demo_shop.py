"""The demo app and the measurements behind the Ship It Live! talk "FastAPI and Pydantic".

HOW TO RUN IT

  1. Install the libraries (Python 3.10 or newer; a virtual environment is a good idea):

         python -m pip install fastapi uvicorn httpx

  2. Run all eight experiments. It takes a few seconds and prints everything:

         python demo_shop.py

  3. Or start the demo app itself, the "Demo shop" with five routes:

         python -m uvicorn demo_shop:app --port 8001

     Open http://127.0.0.1:8001/docs and press "Try it out". Send an empty name and
     a negative price to PUT /items/{item_id}: you will get a 422 with two errors.
     The talk shows three. The third is letters instead of a number in the address;
     the page will not send that, but experiment 3 does.
     Ctrl+C stops the server.

HOW TO READ IT

The shop comes first, about sixty lines: three models and five routes. It has no
database, so its answers are fixed. /users-unfiltered leaks a password hash on
purpose: compare it with /users, and do not copy it. The experiments below the shop
send requests to it and print what comes back.

One route from the talk is not here: POST /items. PUT /items/{item_id} takes the same
model, so use that one.

A saved run is beside this file, in demo_shop_output.txt. Your timings will
differ; everything else should match.

Eight experiments:
  1. where FastAPI decides each parameter comes from (path, query, body)
  2. lax and strict coercion: what Pydantic makes of "3", 3.5, "yes" and dates
  3. the 422: what a bad request actually gets back
  4. response_model: the password hash that does not leak
  5. Depends: one dependency, two users of it, how many calls per request
  6. constraints on a query parameter (from 1 to 100)
  7. validation speed: hand-written checks against Pydantic, five cases
  8. the generated OpenAPI document: paths, schemas, size

Timings are medians of 8 runs.

The saved run: fastapi 0.169.1, pydantic 2.14.4, starlette 1.11.2, Python 3.14.
"""

import json
import statistics
import sys
import timeit
import warnings
from datetime import datetime
from typing import Annotated

# Starlette 1.x warns that TestClient's httpx backend is deprecated (it wants
# httpx2). The experiments below still run on it; the warning is hidden only to keep
# the printout clean. In your own project, read such warnings instead of hiding them.
warnings.filterwarnings("ignore", message=".*httpx.*")

import fastapi
import pydantic
import starlette
from fastapi import Depends, FastAPI, Query
from fastapi.testclient import TestClient
from pydantic import BaseModel, ConfigDict, Field, ValidationError

RUNS = 8


def header(title):
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


# --------------------------------------------------------------- the demo app
class ItemIn(BaseModel):
    name: str = Field(min_length=1, max_length=50)
    price: float = Field(gt=0)
    quantity: int = 1
    tags: list[str] = []


class UserIn(BaseModel):
    email: str
    password: str


class UserOut(BaseModel):
    id: int
    email: str


app = FastAPI(title="Demo shop")


@app.put("/items/{item_id}")
def update_item(item_id: int, item: ItemIn, notify: bool = False):
    return {"item_id": item_id, "item": item, "notify": notify}


@app.get("/items")
def list_items(limit: Annotated[int, Query(ge=1, le=100)] = 10):
    return {"limit": limit}


@app.post("/users", response_model=UserOut)
def create_user(user: UserIn):
    # It returns the whole stored row, hash and all. response_model lets out only id and email.
    return {"id": 1, "email": user.email, "password_hash": "pbkdf2:sha256$600000$..."}


@app.post("/users-unfiltered")
def create_user_unfiltered(user: UserIn):
    # The mistake, on purpose: no response_model, so the hash goes out.
    return {"id": 1, "email": user.email, "password_hash": "pbkdf2:sha256$600000$..."}


CALLS = {"get_db": 0, "cleanup": 0}      # counters for experiment 5


def get_db():
    CALLS["get_db"] += 1
    db = {"connection": "open"}
    try:
        yield db
    finally:
        CALLS["cleanup"] += 1


def get_current_user(db=Depends(get_db)):
    return {"id": 1, "db": id(db)}


@app.get("/me")
def me(user=Depends(get_current_user), db=Depends(get_db)):
    return {"same_db_object": user["db"] == id(db)}


# ---------------------------------------------------------------- experiments
def exp1_sources():
    header("1. Where each parameter comes from (read from the generated OpenAPI)")
    spec = app.openapi()
    op = spec["paths"]["/items/{item_id}"]["put"]
    for p in op["parameters"]:
        print(f"  {p['name']:<10} in: {p['in']:<6} required: {p['required']}")
    body = op["requestBody"]["content"]["application/json"]["schema"]
    print(f"  {'item':<10} in: body   schema: {body['$ref'].split('/')[-1]}")


def exp2_coercion():
    header("2. Lax and strict coercion")

    class Lax(BaseModel):
        n: int
        flag: bool
        when: datetime

    class Strict(BaseModel):
        model_config = ConfigDict(strict=True)
        n: int

    def show(model, field, value, **other):
        data = {**other, field: value}
        try:
            got = getattr(model.model_validate(data), field)
            return f"{type(got).__name__} {got!r}"
        except ValidationError as e:
            return "ERROR " + e.errors()[0]["type"]

    base = {"n": 1, "flag": True, "when": "2026-10-03T12:00:00"}
    rows = [
        ("n", "3"), ("n", 3.0), ("n", 3.5), ("n", "3.5"), ("n", "three"),
        ("flag", "yes"), ("flag", "true"), ("flag", 1), ("flag", "maybe"),
        ("when", "2026-10-03T12:00:00"), ("when", 1790000000),
    ]
    print("  lax (the default):")
    for field, value in rows:
        other = {k: v for k, v in base.items() if k != field}
        print(f"    {field:<5} {value!r:<24} -> {show(Lax, field, value, **other)}")
    print("  strict:")
    for value in ["3", 3, 3.0]:
        print(f"    n     {value!r:<24} -> {show(Strict, 'n', value)}")


def exp3_422():
    header("3. A bad request: PUT /items/abc with an empty name and a negative price")
    client = TestClient(app)
    r = client.put("/items/abc", json={"name": "", "price": -5})
    print(f"  status: {r.status_code}")
    body = r.json()
    print(f"  errors: {len(body['detail'])}")
    for err in body["detail"]:
        print(f"    loc={err['loc']}  type={err['type']}  msg={err['msg']!r}")


def exp4_response_model():
    header("4. response_model filters what leaves")
    client = TestClient(app)
    payload = {"email": "anna@example.com", "password": "hunter2"}
    print(f"  with response_model=UserOut: {client.post('/users', json=payload).json()}")
    print(f"  without it:                  {client.post('/users-unfiltered', json=payload).json()}")


def exp5_depends():
    header("5. Depends: get_db used by the route AND by get_current_user")
    client = TestClient(app)
    CALLS.update(get_db=0, cleanup=0)
    for _ in range(3):
        r = client.get("/me")
    print(f"  3 requests -> get_db called {CALLS['get_db']} times, cleanup ran {CALLS['cleanup']} times")
    print(f"  both received the same object: {r.json()['same_db_object']}")

    app.dependency_overrides[get_db] = lambda: {"connection": "fake"}
    CALLS.update(get_db=0, cleanup=0)
    client.get("/me")
    print(f"  with dependency_overrides[get_db]: real get_db called {CALLS['get_db']} times")
    app.dependency_overrides.clear()


def exp6_constraints():
    header("6. Query(ge=1, le=100) on ?limit=")
    client = TestClient(app)
    for q in ["", "?limit=50", "?limit=500", "?limit=0", "?limit=ten"]:
        r = client.get("/items" + q)
        detail = r.json()["detail"][0]["type"] if r.status_code == 422 else r.json()
        print(f"  /items{q:<12} -> {r.status_code}  {detail}")


# ------------------------------------------------------ 7. validation speed
def exp7_speed():
    header(f"7. Validating one order, microseconds per call (medians of {RUNS})")

    class Order(BaseModel):
        id: int
        customer: str = Field(min_length=1)
        total: float = Field(ge=0)
        paid: bool
        items: list[str]
        note: str | None = None

    data = {"id": 42, "customer": "Anna", "total": 19.5, "paid": True,
            "items": ["book", "pen", "lamp"], "note": None}
    raw = json.dumps(data).encode()

    # Not an exact twin of Order: Pydantic also converts "42" to 42, and this does not.
    def by_hand(d):
        if not isinstance(d.get("id"), int):
            raise ValueError("id")
        if not isinstance(d.get("customer"), str) or not d["customer"]:
            raise ValueError("customer")
        if not isinstance(d.get("total"), (int, float)) or d["total"] < 0:
            raise ValueError("total")
        if not isinstance(d.get("paid"), bool):
            raise ValueError("paid")
        if not isinstance(d.get("items"), list) or not all(isinstance(i, str) for i in d["items"]):
            raise ValueError("items")
        if d.get("note") is not None and not isinstance(d["note"], str):
            raise ValueError("note")
        return d

    cases = [
        ("hand-written checks on a dict", lambda: by_hand(data)),
        ("Order.model_validate(dict)", lambda: Order.model_validate(data)),
        ("json.loads + hand-written", lambda: by_hand(json.loads(raw))),
        ("json.loads + model_validate", lambda: Order.model_validate(json.loads(raw))),
        ("Order.model_validate_json(bytes)", lambda: Order.model_validate_json(raw)),
    ]
    number = 50_000
    for label, fn in cases:
        runs = timeit.repeat(fn, number=number, repeat=RUNS)
        us = statistics.median(runs) / number * 1e6
        print(f"  {label:<34} {us:6.2f} us")


def exp8_openapi():
    header("8. The generated OpenAPI document for the demo app")
    spec = app.openapi()
    text = json.dumps(spec, indent=2)
    print(f"  openapi version: {spec['openapi']}")
    print(f"  paths: {len(spec['paths'])}   schemas: {len(spec['components']['schemas'])}")
    print(f"  schemas: {', '.join(sorted(spec['components']['schemas']))}")
    print(f"  size: {len(text):,} characters, {text.count(chr(10)) + 1:,} lines")
    print("  lines of it written by hand: 0")


if __name__ == "__main__":
    print(f"python {sys.version.split()[0]} on {sys.platform}; fastapi {fastapi.__version__}, "
          f"pydantic {pydantic.__version__}, starlette {starlette.__version__}")
    print(f"run at {datetime.now():%Y-%m-%d %H:%M}")
    exp1_sources()
    exp2_coercion()
    exp3_422()
    exp4_response_model()
    exp5_depends()
    exp6_constraints()
    exp7_speed()
    exp8_openapi()
