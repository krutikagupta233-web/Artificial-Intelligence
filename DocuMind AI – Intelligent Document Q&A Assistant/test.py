from fastapi import FastAPI

app=FastAPI()

# Default route
@app.get("/")
def read_root():
    return{"message": "Welcome to the FastAPI application"}

@app.get("/user")
def home(name:str):
    print(name)
    return{
        "message":f"Hello,{name}! Welcome to the FastAPI application."
    }

if __name__=="__main__":
    import uvicorn
    uvicorn.run(app,host="0.0.0.0",port=8001)