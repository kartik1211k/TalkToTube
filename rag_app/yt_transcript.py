from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage,SystemMessage,AIMessage
import os
os.environ["OPENAI_API_KEY"]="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"

video_id = "CBYhVcO4WgI" # only the ID, not full URL

try:
    # If you don’t care which language, this returns the “best” one
    api=YouTubeTranscriptApi()
    trans = api.fetch(video_id, languages=["en"])

    # Flatten it to plain text
    transcript = " ".join(chunk.text for chunk in trans)

except TranscriptsDisabled:
    print("No captions available for this video.")


doc = Document(
    page_content=transcript,
    metadata={"source": "youtube", "video_id": video_id}
 )

splitter= RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
chunks=splitter.split_documents([doc])

embedding=HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')

vector_store = FAISS.from_documents(chunks, embedding)
vector_store.index_to_docstore_id

retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})

model=ChatOpenAI(model_name="gpt-4o-mini", temperature=0)

prompt = PromptTemplate(
    template="""
You are a helpful assistant.
Answer ONLY from the provided transcript context.
If the context is insufficient, just say you don't know.

Previous conversation (for reference):
{chat_history}

Transcript context:
{context}

Current question:
{question}
""",
    input_variables=["chat_history", "context", "question"]
)


def format_text(retrieved_docs):
    return "\n\n".join(doc.page_content for doc in retrieved_docs)

def format_chat_history(history):
    return "\n".join(
        f"{msg.type.upper()}: {msg.content}"
        for msg in history[-6:]   # last 3 turns only
    )



parallel_chain=RunnableParallel({
    'context': retriever|RunnableLambda(format_text),
    'question': RunnablePassthrough(),
    'chat_history': lambda _: format_chat_history(chat_history)
})

parser=StrOutputParser()
chain = parallel_chain|prompt|model|parser

chat_history=[
   SystemMessage(content='you are a good ai assistant')
]
while True:
   user_input= input('you: ')
   chat_history.append(HumanMessage(content=user_input))
   if user_input=="exit":
      break
   result = chain.invoke(user_input)
   chat_history.append(AIMessage(content=result))
   print('AI:-',(result))

