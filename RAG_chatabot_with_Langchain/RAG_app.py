import warnings
warnings.filterwarnings("ignore")

import os, glob
import shutil
from pathlib import Path

# 使用 langchain_openai 来调用兼容 OpenAI 协议的模型（包括智谱）
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

# langchain components
from langchain.prompts import PromptTemplate, ChatPromptTemplate
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory

# document loaders
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    DirectoryLoader,
    CSVLoader,
    Docx2txtLoader,
)

# text_splitter
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Vector store
from langchain_community.vectorstores import Chroma

# Streamlit
import streamlit as st

# ==========================================
# 1. 页面配置与自定义 CSS
# ==========================================
st.set_page_config(
    page_title="RAG 智能知识库",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp { font-family: "Source Sans Pro", sans-serif; }
    .main .block-container { padding-top: 2rem; padding-bottom: 2rem; }
    [data-testid="stSidebar"] { background-color: #f8f9fa; border-right: 1px solid #e9ecef; }
    .stChatMessage { border-radius: 10px; padding: 10px; margin-bottom: 10px; }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    div.stButton > button {
        width: 100%; border-radius: 5px; height: 3em;
        background-color: #4A90E2; color: white; border: none;
    }
    div.stButton > button:hover { background-color: #357ABD; color: white; }
</style>
""", unsafe_allow_html=True)


# ==========================================
# 2. 默认配置与路径
# ==========================================

# 默认的系统提示词模板
DEFAULT_SYSTEM_PROMPT = """你是一个专业的智能助手。请基于以下 <context> 标签中的内容回答用户的问题。
如果上下文中没有答案，请直接说你不知道，不要编造。
请用友好的语气回答。

<context>
{context}
</context>

用户问题: {question}
"""

list_LLM_providers = ["Zhipu AI (智谱)", "OpenAI", "Google Gemini"]
TMP_DIR = Path(__file__).resolve().parent.joinpath("data", "tmp")
LOCAL_VECTOR_STORE_DIR = Path(__file__).resolve().parent.joinpath("data", "vector_stores")

os.makedirs(TMP_DIR, exist_ok=True)
os.makedirs(LOCAL_VECTOR_STORE_DIR, exist_ok=True)

# ==========================================
# 3. 核心逻辑函数
# ==========================================

def select_embeddings_model():
    """配置 Embedding 模型"""
    provider = st.session_state.LLM_provider
    if provider == "Zhipu AI (智谱)":
        if not st.session_state.zhipu_api_key: raise ValueError("请先输入智谱 API Key")
        embeddings = OpenAIEmbeddings(
            openai_api_key=st.session_state.zhipu_api_key,
            openai_api_base="https://open.bigmodel.cn/api/paas/v4/",
            model="embedding-2",
            chunk_size=16
        )
    elif provider == "OpenAI":
        if not st.session_state.openai_api_key: raise ValueError("请先输入 OpenAI API Key")
        embeddings = OpenAIEmbeddings(api_key=st.session_state.openai_api_key)
    elif provider == "Google Gemini":
        if not st.session_state.google_api_key: raise ValueError("请先输入 Google API Key")
        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/embedding-001", google_api_key=st.session_state.google_api_key
        )
    else:
        raise ValueError("未知的 Provider")
    return embeddings


def process_documents_and_create_vectorstore():
    """新建知识库"""
    st.session_state.error_message = ""
    if not st.session_state.uploaded_file_list:
        st.toast("⚠️ 请先上传文件", icon="⚠️")
        return
    if not st.session_state.new_vector_store_name:
        st.toast("⚠️ 请输入知识库名称", icon="⚠️")
        return

    try:
        with st.spinner("🔄 正在构建知识库..."):
            # 1. 清理旧文件
            files = glob.glob(TMP_DIR.as_posix() + "/*")
            for f in files:
                try: os.remove(f)
                except: pass

            # 2. 保存新文件
            documents = []
            for uploaded_file in st.session_state.uploaded_file_list:
                temp_path = os.path.join(TMP_DIR.as_posix(), uploaded_file.name)
                with open(temp_path, "wb") as temp_file:
                    temp_file.write(uploaded_file.read())

            # 3. 加载
            loaders = [
                DirectoryLoader(TMP_DIR.as_posix(), glob="**/*.txt", loader_cls=TextLoader),
                DirectoryLoader(TMP_DIR.as_posix(), glob="**/*.pdf", loader_cls=PyPDFLoader),
                DirectoryLoader(TMP_DIR.as_posix(), glob="**/*.docx", loader_cls=Docx2txtLoader),
                DirectoryLoader(TMP_DIR.as_posix(), glob="**/*.csv", loader_cls=CSVLoader, loader_kwargs={"encoding":"utf8"}),
            ]
            for loader in loaders:
                try: documents.extend(loader.load())
                except: pass

            if not documents:
                st.error("❌ 未能识别内容")
                return

            # 4. 切分文档 (修改点：减小 chunk_size 以防万一)
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
            raw_chunks = text_splitter.split_documents(documents)

            # 5. 关键修复：清洗数据，剔除空字符串 (修复 1210 错误的核心)
            chunks = []
            for doc in raw_chunks:
                # 只有当内容不为空，且去除空格后长度大于0时才保留
                if doc.page_content and doc.page_content.strip():
                    chunks.append(doc)

            if not chunks:
                st.error("❌ 文档切分后没有有效内容")
                return
            
            # 显示切分结果（调试用，可选）
            print(f"DEBUG: 有效切片数量: {len(chunks)}")

            # 6. Embedding 与 存库
            embeddings = select_embeddings_model()
            persist_dir = LOCAL_VECTOR_STORE_DIR.joinpath(st.session_state.new_vector_store_name).as_posix()
            
            if os.path.exists(persist_dir): shutil.rmtree(persist_dir)

            st.session_state.vector_store = Chroma.from_documents(
                documents=chunks, embedding=embeddings, persist_directory=persist_dir
            )
            
            init_chain_from_vectorstore(st.session_state.vector_store)
            st.toast(f"✅ 知识库 [{st.session_state.new_vector_store_name}] 创建成功！", icon="✅")

    except Exception as e:
        # 打印详细错误到终端以便调试
        import traceback
        traceback.print_exc()
        st.error(f"创建失败: {e}")


def load_existing_vectorstore():
    """加载已有知识库"""
    selected = st.session_state.selected_vector_store
    if not selected or selected == "请选择...": return
    try:
        with st.spinner(f"🔄 正在加载 [{selected}]..."):
            path = LOCAL_VECTOR_STORE_DIR.joinpath(selected).as_posix()
            embeddings = select_embeddings_model()
            st.session_state.vector_store = Chroma(
                embedding_function=embeddings, persist_directory=path
            )
            init_chain_from_vectorstore(st.session_state.vector_store)
            st.toast(f"✅ 已切换至 [{selected}]", icon="📂")
    except Exception as e:
        st.error(f"加载失败: {e}")


def init_chain_from_vectorstore(vector_store):
    """从向量库初始化对话链 (支持自定义 Prompt)"""
    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 5})
    
    # 1. 独立问题 Prompt (用于多轮对话)
    condense_prompt = PromptTemplate.from_template(
        "Given the chat history and a follow up question, rephrase the follow up question to be a standalone question.\n\nHistory: {chat_history}\nQuestion: {question}\nStandalone Question:"
    )
    
    # 2. 获取用户自定义的 Prompt 或默认 Prompt
    custom_template = st.session_state.get("custom_prompt_template", DEFAULT_SYSTEM_PROMPT)
    
    # 安全检查：必须包含 context 和 question 占位符
    if "{context}" not in custom_template or "{question}" not in custom_template:
        st.error("❌ 错误：自定义提示词必须包含 '{context}' 和 '{question}' 占位符！将使用默认提示词。")
        custom_template = DEFAULT_SYSTEM_PROMPT
    
    answer_prompt = ChatPromptTemplate.from_template(custom_template)

    # 3. 初始化 LLM
    llm = None
    provider = st.session_state.LLM_provider
    temp = st.session_state.temperature
    model_name = st.session_state.selected_model_name

    if provider == "Zhipu AI (智谱)":
        llm = ChatOpenAI(
            model=model_name, api_key=st.session_state.zhipu_api_key,
            base_url="https://open.bigmodel.cn/api/paas/v4/", temperature=temp
        )
    elif provider == "OpenAI":
        llm = ChatOpenAI(
            model=model_name, api_key=st.session_state.openai_api_key, temperature=temp
        )
    elif provider == "Google Gemini":
        llm = ChatGoogleGenerativeAI(
            model=model_name, google_api_key=st.session_state.google_api_key, temperature=temp
        )

    if not llm: return

    # 4. Memory & Chain
    memory = ConversationBufferMemory(
        return_messages=True, memory_key="chat_history", output_key="answer", input_key="question"
    )
    st.session_state.memory = memory
    st.session_state.chain = ConversationalRetrievalChain.from_llm(
        llm=llm, retriever=retriever, condense_question_prompt=condense_prompt,
        combine_docs_chain_kwargs={"prompt": answer_prompt},
        memory=memory, return_source_documents=True, verbose=True
    )
    
    # 重置对话
    st.session_state.messages = [{"role": "assistant", "content": "配置已更新。请问有什么问题？"}]


# ==========================================
# 4. 侧边栏 UI
# ==========================================
def render_sidebar():
    with st.sidebar:
        st.header("⚙️ 设置与数据")
        
        # --- 1. 模型配置 ---
        with st.expander("1. 模型配置", expanded=False):
            st.session_state.LLM_provider = st.selectbox("选择服务商", list_LLM_providers)
            
            if st.session_state.LLM_provider == "Zhipu AI (智谱)":
                st.session_state.zhipu_api_key = st.text_input("API Key", type="password")
                st.session_state.selected_model_name = st.selectbox("模型", ["glm-4-flash", "glm-4", "glm-4-plus"])
            elif st.session_state.LLM_provider == "OpenAI":
                st.session_state.openai_api_key = st.text_input("API Key", type="password")
                st.session_state.selected_model_name = st.selectbox("模型", ["gpt-3.5-turbo", "gpt-4-turbo"])
            elif st.session_state.LLM_provider == "Google Gemini":
                st.session_state.google_api_key = st.text_input("API Key", type="password")
                st.session_state.selected_model_name = "gemini-pro"
            
            st.session_state.temperature = st.slider("随机性", 0.0, 1.0, 0.1)

        # --- 2. 知识库管理 ---
        st.write("---")
        st.subheader("2. 知识库管理")
        tab_load, tab_create = st.tabs(["📂 加载现有", "➕ 新建库"])
        
        with tab_load:
            try: existing_stores = [d.name for d in LOCAL_VECTOR_STORE_DIR.iterdir() if d.is_dir()]
            except: existing_stores = []
            st.session_state.selected_vector_store = st.selectbox("选择知识库", ["请选择..."] + existing_stores, label_visibility="collapsed")
            st.button("确认加载", on_click=load_existing_vectorstore)
            
        with tab_create:
            st.session_state.new_vector_store_name = st.text_input("新库名称")
            st.session_state.uploaded_file_list = st.file_uploader("上传文档", accept_multiple_files=True, type=["pdf", "txt", "docx"], label_visibility="collapsed")
            st.button("开始创建", on_click=process_documents_and_create_vectorstore)

        # --- 3. 自定义提示词 (新增部分) ---
        st.write("---")
        with st.expander("3. 自定义提示词 (Prompt)", expanded=False):
            st.caption("⚠️ 必须包含 `{context}` 和 `{question}` 占位符")
            
            # 初始化 session 中的 prompt
            if "custom_prompt_template" not in st.session_state:
                st.session_state.custom_prompt_template = DEFAULT_SYSTEM_PROMPT

            prompt_input = st.text_area(
                "编辑 System Prompt", 
                value=st.session_state.custom_prompt_template, 
                height=300,
                label_visibility="collapsed"
            )

            # 更新 Prompt 的逻辑
            if st.button("🔄 应用新提示词"):
                st.session_state.custom_prompt_template = prompt_input
                # 如果当前已经加载了向量库，则立即重建 Chain
                if "vector_store" in st.session_state:
                    init_chain_from_vectorstore(st.session_state.vector_store)
                    st.toast("✅ 提示词已更新，机器人将使用新设定回答！", icon="🎭")
                else:
                    st.toast("✅ 提示词已保存 (请先加载知识库)", icon="💾")

        # --- 4. 其他 ---
        st.write("---")
        if st.button("🗑️ 清空对话历史"):
            st.session_state.messages = [{"role": "assistant", "content": "对话已重置。"}]
            if "memory" in st.session_state: st.session_state.memory.clear()


# ==========================================
# 5. 主界面 UI
# ==========================================
def render_chat_area():
    st.title("💬 智能文档助手")
    st.caption("基于 RAG 技术 | Powered by Zhipu AI & LangChain")
    
    if "chain" not in st.session_state:
        st.info("👈 请在左侧侧边栏 **加载** 或 **创建** 一个知识库。")
        return

    # 显示历史
    for msg in st.session_state.messages:
        avatar = "🤖" if msg["role"] == "assistant" else "🧑‍💻"
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(msg["content"])

    # 输入与回答
    if prompt := st.chat_input("输入你的问题..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user", avatar="🧑‍💻"):
            st.markdown(prompt)

        with st.chat_message("assistant", avatar="🤖"):
            message_placeholder = st.empty()
            message_placeholder.markdown("🤔 正在思考...")
            try:
                response = st.session_state.chain.invoke({"question": prompt})
                answer = response["answer"]
                source_docs = response["source_documents"]
                
                full_response = answer + "\n\n"
                with st.expander("📚 参考文档来源"):
                    for i, doc in enumerate(source_docs):
                        source_name = doc.metadata.get('source', '未知文件').split('/')[-1]
                        st.markdown(f"**来源 {i+1}:** `{source_name}`")
                        st.caption(f"...{doc.page_content[:200]}...")

                message_placeholder.markdown(full_response)
                st.session_state.messages.append({"role": "assistant", "content": full_response})
            except Exception as e:
                message_placeholder.error(f"发生错误: {e}")

if __name__ == "__main__":
    if "zhipu_api_key" not in st.session_state: st.session_state.zhipu_api_key = ""
    if "openai_api_key" not in st.session_state: st.session_state.openai_api_key = ""
    if "google_api_key" not in st.session_state: st.session_state.google_api_key = ""
    
    render_sidebar()
    render_chat_area()