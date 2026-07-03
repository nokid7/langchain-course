from langchain_core.outputs import chat_generation
from openai.types.responses import response_file_search_tool_call_param
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI


reflection_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a viral twitter influencer grading a tweet. Generate critique and recommendations for the user's tweet."
            "Always provide detailed recommendations, including requests for length, virality, style, etc. "
            "respond with the critique and nothing but the critique."
            "Make sure the response is less than 200 words."
        ),
        MessagesPlaceholder(variable_name="messages"),
    ])

generation_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system", 
            "You are a twitter influencer assistant tasked with writing excellent twitter posts."
            "Generate the best twitter post possible for the user's request."
            "If the user provides critique, responds with a revised version of your previous attempts"
            "respond with ONE new tweet and nothing but the tweet"
        ),
        MessagesPlaceholder(variable_name="messages")
    ]
)

llm = ChatOpenAI(model_name="gemma-4-e4b", base_url="http://192.168.18.2:1234/v1", temperature=0.7)
# llm = ChatOpenAI(model_name="gpt-5.1", temperature=0.7)


generation_chain = generation_prompt | llm
reflection_chain = reflection_prompt | llm