from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.retrieval import create_retrieval_chain

# ==================================================
# 请替换成你自己的 API Keys
DEEPSEEK_API_KEY = "sk-4dcb4dd92a1643d8a5d62da99bbc786e"      # 用于对话
SILICON_API_KEY = "sk-lsczqrknaykhbsiufnjxlbqtiqczwvxhystptimsfwervubd"         # 用于 Embedding
# ==================================================

# 1. 加载PDF文件
loader = PyPDFLoader("test.pdf")
docs = loader.load()
print(f"✅ 成功加载 {len(docs)} 页PDF")

# 2. 分割文本
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(docs)
print(f"✅ 成功分割为 {len(chunks)} 个文本块")

# 3. 创建向量库（使用硅基流动的 Embedding 服务）
embeddings = OpenAIEmbeddings(
    model="BAAI/bge-large-zh-v1.5",
    openai_api_key=SILICON_API_KEY,
    openai_api_base="https://api.siliconflow.cn/v1"
)
vectorstore = Chroma.from_documents(chunks, embeddings)
retriever = vectorstore.as_retriever()
print("✅ 向量库创建成功")

# 4. 初始化大模型（使用 DeepSeek）
llm = ChatOpenAI(
    model="deepseek-chat",
    openai_api_key=DEEPSEEK_API_KEY,
    openai_api_base="https://api.deepseek.com/v1"
)

# 5. 定义提示模板
system_prompt = """
你是一个基于文档内容的问答助手。请根据以下提供的上下文来回答用户的问题。
如果上下文信息不足以回答问题，请直接说明你不知道，不要编造答案。

上下文：
{context}
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}")
])

# 6. 创建问答链
question_answer_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(retriever, question_answer_chain)
print("✅ 问答链创建成功，准备就绪！")
print("-" * 50)

# 7. 交互式问答
if __name__ == "__main__":
    while True:
        question = input("\n❓ 请输入你的问题（输入 q 退出）：")
        if question.lower() == 'q':
            print("👋 再见！")
            break
        response = rag_chain.invoke({"input": question})
        print(f"\n💡 回答：{response['answer']}")
        print("-" * 50)