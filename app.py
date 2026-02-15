import gradio as gr
from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama.chat_models import ChatOllama
from langchain_core.runnables import RunnablePassthrough
from langchain_classic.retrievers import MultiQueryRetriever

local_path = "sartname.pdf"

loader = UnstructuredPDFLoader(file_path=local_path, language="tr")
data = loader.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = text_splitter.split_documents(data)

vector_db = Chroma.from_documents(
    documents=chunks,
    embedding=OllamaEmbeddings(model="embeddinggemma"),
    collection_name="local-data"
)

local_model = "gemma3:4b"
llm = ChatOllama(model=local_model)

QUERY_PROMPT = PromptTemplate(
    input_variables=["question"],
    template="""Sen bir yapay zeka dil modeli asistanısın. Görevin, bir vektör veritabanından 
    ilgili belgeleri geri çağırmak amacıyla, verilen kullanıcı sorusunun 2 farklı versiyonunu 
    oluşturmaktır. Kullanıcı sorusuna birden fazla bakış açısı getirerek, kullanıcının 
    mesafe tabanlı benzerlik aramasının bazı kısıtlamalarını aşmasına yardımcı olmayı 
    hedefliyorsun. Bu alternatif soruları yeni satırlarla ayrılmış şekilde sun.
    Orijinal soru: {question}""",
)

retriever = MultiQueryRetriever.from_llm(
    vector_db.as_retriever(),
    llm,
    prompt=QUERY_PROMPT
)

template = """
Soruya SADECE aşağıdaki bağlamı temel alarak cevap ver:
{context}
Soru: {question}
"""

prompt = ChatPromptTemplate.from_template(template)

chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

def chat_with_pdf(message, history):
    response = chain.invoke(message)
    return response

demo = gr.ChatInterface(
    fn=chat_with_pdf,
    title="TÜBİTAK 2209 Chatbot",
    description="TÜBİTAK 2209 Hakkında Sorular Sorun",
    examples=["Ekipler En Fazla Kaç Kişi Olabilir?", "Değerlendirme Kriterleri Neler?"]
)

if __name__ == "__main__":
    demo.launch()
