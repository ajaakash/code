import oci
from config import ENDPOINT, COMPARTMENT_ID,MODEL_ID
from langchain_oci import ChatOCIGenAI
from pathlib import Path
 
client = oci.generative_ai_inference.GenerativeAiInferenceClient(
    oci.config.from_file(),
    service_endpoint=ENDPOINT,
    retry_strategy=oci.retry.DEFAULT_RETRY_STRATEGY,
    timeout=(10,120)
)
 
llm = ChatOCIGenAI(
    model_id=MODEL_ID,
    service_endpoint=ENDPOINT,
    compartment_id=COMPARTMENT_ID,
    client=client,
    model_kwargs={
        'temperature': 0.0,
        "max_tokens": 4000
    }
)
 
q = Path("/home/coder/project/workspace/Project/q.txt").read_text()
test = Path("/home/coder/project/workspace/pytest/tests.py").read_text()
file = "agent.py"
 
prompt = f"""Write a optimal python code to pass all the test cases in this format: filename.py <code> END, avoid ```, and any comments or markdowns, generate only code, test.py{test}, and question:{q}"""
 
response=llm.invoke(prompt)
code = response.content
Path(file).write_text(code)
print("Written successfulyy")
 
