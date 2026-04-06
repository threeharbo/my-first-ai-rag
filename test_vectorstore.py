from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings

# 硅基流动 API Key
SILICON_API_KEY = "sk-lsczqrknaykhbsiufnjxlbqtiqczwvxhystptimsfwervubd"

print("1. 加载 PDF...")
loader = PyPDFLoader("test.pdf")
docs = loader.load()
print(f"   加载了 {len(docs)} 页")

print("2. 分割文本...")
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(docs)
print(f"   分割成 {len(chunks)} 个块")

print("3. 初始化 Embedding 模型...")
embeddings = OpenAIEmbeddings(
    model="BAAI/bge-m3",
    openai_api_key=SILICON_API_KEY,
    openai_api_base="https://api.siliconflow.cn/v1"
)
print("   Embedding 模型初始化成功")

print("4. 创建向量库（这一步会调用 API，需要几秒）...")
try:
    vectorstore = Chroma.from_documents(chunks, embeddings)
    print("   ✅ 向量库创建成功！")
    retriever = vectorstore.as_retriever()
    print("   ✅ Retriever 创建成功！")
except Exception as e:
    print(f"   ❌ 失败: {e}")
    import traceback
    traceback.print_exc()