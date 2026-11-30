
import oci
from pathlib import Path
from langchain_oci import ChatOCIGenAI
from config import ENDPOINT,COMPARTMENT_ID,MODEL_ID
 
client = oci.generative_ai_inference.GenerativeAiInferenceClient(
    oci.config.from_file(),
    service_endpoint=ENDPOINT,
    retry_strategy=oci.retry.DEFAULT_RETRY_STRATEGY,
    timeout=(10,300)
)
llm = ChatOCIGenAI(
    model_id = MODEL_ID,
    service_endpoint = ENDPOINT,
    compartment_id = COMPARTMENT_ID,
    client = client,
    model_kwargs={
        "temperature":0,
        "max_tokens":4000
    }
)
 
def read_file(filename):
    with open(filename,"r") as f:
        return f.read()
 
con = read_file("config.py")
test = read_file("t.txt")
error = read_file("errors.txt")
 
prompt = f"""
Write the complete agents.py implementation that passes all tests below.
 
Use config.py as the configuration.
Follow the pytest assertions exactly.
Return only python code.
Use t.txt file to return the code and pass all test cases for all files mentioned above in the prompt.
Remember to give a comment line with file name above the code.
 
 
 
 
 
CONFIG: {con}
TESTS : {test}
 
 
QUESTIONS :
 
ERROR: {error}
 
 
 
 
 
"""
 
response = llm.invoke(prompt)
answer = response.content.strip()
 
with open("ans.txt","w") as f:
    f.write(answer)
 
print("done")
 
   
 
