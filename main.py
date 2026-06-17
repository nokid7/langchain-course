from langchain_core.language_models import chat_model_stream
from langchain_core import prompt_values
import os

from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate

from langchain_openai import ChatOpenAI

load_dotenv()


def main():
    information = """
    Carl Edward Sagan (/ˈseɪɡən/; SAY-gən; November 9, 1934 – December 20, 1996)[4] was an American astronomer, planetary scientist and science communicator. Initially an assistant professor at Harvard, Sagan later moved to Cornell, where he was the David Duncan Professor of Astronomy and Space Sciences and directed the Laboratory for Planetary Studies. He played an active role in the Mariner, Viking and Voyager programs. He published more than 600 scientific papers and articles and several popular science books, starting with The Cosmic Connection.[5][6] He won the Pulitzer Prize for General Nonfiction for The Dragons of Eden. He is widely regarded as one of the most influential science communicators of his generation.[7]

    He co-wrote and narrated the 1980 documentary series Cosmos: A Personal Voyage, which has been seen by at least 500 million people in 60 countries and won two Emmy Awards and a Peabody Award.[8] Cosmos, the companion volume, was the bestselling science book to date.

    A lifelong science fiction fan, Sagan entered the genre with Contact, which was adapted as the film of the same name. He was a founding member and first president of the Planetary Society. He proposed the Pale Blue Dot photograph of Earth taken by Voyager 1.[9]

    He had a lifelong interest in the possibility of extraterrestrial life and is generally credited with contributions to the Arecibo message, with a much more significant role developing the Pioneer plaques and the Voyager Golden Record, universal messages that could potentially be understood by any intelligence that might find them. He promoted skepticism and the scientific method, particularly in his penultimate book The Demon-Haunted World. He popularized a toolkit for critical thinking.[10] He made famous the maxim "Extraordinary claims require extraordinary evidence." The phrase "Billions and billions" was attributed to him, although he never said it; he did use it as the title of his last book. Sagan received numerous awards and honors, including the NASA Distinguished Public Service Medal and the National Academy of Sciences Public Welfare Medal. He married three times and had five children. After developing myelodysplasia, Sagan died of pneumonia at the age of 62 on December 20, 1996.
    """
    # question = "What is the most important scientific discovery made by Carl Sagan?"

    summary_template = """
    given the information {information} about a person I want you to create:
    1. A short summary
    2. two interesting facts about them
    """

    summary_prompt_template = PromptTemplate(
        input_variables=["information"], template=summary_template
    )

    # llm = ChatOpenAI(temperature=0, model="gpt-5")
    llm = ChatOpenAI( base_url="http://localhost:1234/v1", api_key="not-needed"
    )
    chain = summary_prompt_template | llm

    response = chain.invoke(input={"information": information})

    print(response.content)


if __name__ == "__main__":
    main()
