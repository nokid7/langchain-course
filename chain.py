import datetime

from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import HumanMessage
from langchain_core.output_parsers.openai_tools import (JsonOutputToolsParser,
                                                        PydanticToolsParser)
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI

from schemas import AnswerQuestion, RevisedAnswer

# llm = ChatOpenAI(model="gpt-4-turbo", temperature=0)
llm = ChatOpenAI(
    model="gemma-4-e4b", base_url="http://192.168.18.2:1234/v1", temperature=0
)

parser = JsonOutputToolsParser(return_id=True)
pydantic_parser = PydanticToolsParser(tools=[AnswerQuestion])


actor_prompt_template = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are an expert researcher
        Current time: {time}
        
        1. {first_instruction}
        2. Reflect and critique your answer. Be severe to maximize improvement
        3. Recommend search queries to research information and improve your answer.
        """,
        ),
        MessagesPlaceholder(variable_name="messages"),
        ("system", "Answer the user's question above using the required format."),
    ]
).partial(time=datetime.datetime.now().isoformat())


first_responder_prompt_template = actor_prompt_template.partial(
    first_instruction="Provide a detailed ~250 word answer."
)
first_responder = first_responder_prompt_template | llm.bind_tools(
    tools=[AnswerQuestion], tool_choice="AnswerQuestion"
)


revise_instruction = """Revise your previous answer using the new information.
        - You should use previous critique to add important information to your answer.
        - You MUSt include numerical citation in your revised answer to ensure it can be verified.
        - Add a "Reference" section to the bottom of your answer (which does not count towards the word limit). In form of 
            - [1] https://example.com
            - [2] https://example.com
            - [3] https://example.com
        - You should use the previous critique to remove superfluous information from your answer and make SURE it is not mure than 250 words.
"""

revisor = actor_prompt_template.partial(
    first_instruction=revise_instruction
) | llm.bind_tools(tools=[RevisedAnswer], tool_choice="RevisedAnswer")

if __name__ == "__main__":
    human_message = HumanMessage(content="How can AI help disabled people?")

    # first_responder_result = first_responder.invoke({"messages": [human_message]})

    chain = (
        first_responder_prompt_template
        | llm.bind_tools(tools=[AnswerQuestion], tool_choice="AnswerQuestion")
        | pydantic_parser
    )
    # For local model
    # chain = (
    #     first_responder_prompt_template
    #     | llm.bind_tools(tools=[AnswerQuestion], tool_choice="required")
    #     | pydantic_parser )

    res = chain.invoke(input={"messages": [human_message]})
    print(res)
