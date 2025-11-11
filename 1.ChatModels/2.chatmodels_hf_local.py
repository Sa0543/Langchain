from langchain_huggingface import ChatHuggingFace,HuggingFacePipeline

llm = HuggingFacePipeline.from_model_id(
    model_id = 'meta-llama/Meta-Llama-3-8B-Instruct',
    task = 'text-generation',
    pipeline_kwargs = dict(temperature=0.7, max_new_tokens=256)
)

model = ChatHuggingFace(llm=llm)

result = model.invoke("What is the capital of India?")  
print(result.content)