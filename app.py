from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from routers import rickroll

app = FastAPI(title="SharkPrivateAPI", description="SharkBot")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(rickroll.router)


@app.get("/", include_in_schema=False)
async def index():
    return RedirectResponse(url="/docs")
