from langchain_community.document_loaders import CSVLoader

loader = CSVLoader(file_path='8.Doc_loaders/train.csv')

docs = loader.load()

print(len(docs))
print(docs[1])