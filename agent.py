"""
agent.py
========
The LangGraph agent behind the chat. The language model decides which of three tools to
call: the trained price model, sales statistics per region, or a search of the project
report (RAG).
"""

import os
import re
from functools import lru_cache
from typing import List, Literal, Optional

import joblib
import pandas as pd
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import tool
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from sklearn.feature_extraction.text import TfidfVectorizer

from llm_provider import AIUnavailableError, invoke_with_tools

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.pkl")
DATASET_PATH = os.path.join(BASE_DIR, "data", "melbourne_housing.csv")
REPORT_DIR = os.path.join(BASE_DIR, "report")

# Optional details of a property, and what they are called in an answer.
DETAILS = {
    "Bathroom": "bathrooms",
    "Car": "car spaces",
    "Landsize": "land size",
    "BuildingArea": "building area",
    "HouseAge": "age",
}
MIN_SIMILAR = 5

PropertyType = Literal["h", "u", "t"]
Region = Literal[
    "Northern Metropolitan",
    "Western Metropolitan",
    "Southern Metropolitan",
    "Eastern Metropolitan",
    "South-Eastern Metropolitan",
    "Northern Victoria",
    "Western Victoria",
    "Eastern Victoria",
]


@lru_cache(maxsize=1)
def _price_model():
    return joblib.load(MODEL_PATH)


@lru_cache(maxsize=1)
def _sales() -> pd.DataFrame:
    sales = pd.read_csv(DATASET_PATH)
    sold = pd.to_datetime(sales["Date"], dayfirst=True)
    sales["HouseAge"] = sold.dt.year - sales["YearBuilt"]
    sales["Place"] = sales["Suburb"].str.strip().str.lower()
    return sales


@lru_cache(maxsize=1)
def _suburbs() -> pd.DataFrame:
    """The usual region and distance of every suburb, by its name in lower case."""
    sales = _sales().dropna(subset=["Regionname"])
    return sales.groupby("Place").agg(
        Regionname=("Regionname", lambda regions: regions.mode()[0]),
        Distance=("Distance", "median"),
    )


def _typical(place: str, property_type: str, rooms: int) -> dict:
    """
    Median details of similar properties in a suburb: a house in the centre has far less
    land than the median of the whole city, which the pipeline would use.
    """
    sales = _sales()
    same_type = sales[(sales["Place"] == place) & (sales["Type"] == property_type)]
    same_size = same_type[same_type["Rooms"] == rooms]
    similar = same_size if len(same_size) >= MIN_SIMILAR else same_type
    if len(similar) < MIN_SIMILAR:
        return {}
    return similar[list(DETAILS)].median().dropna().to_dict()


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------
@tool
def predict_property_price(
    rooms: int,
    property_type: PropertyType,
    suburb: Optional[str] = None,
    regionname: Optional[Region] = None,
    distance: Optional[float] = None,
    bedroom2: Optional[int] = None,
    bathroom: Optional[int] = None,
    car: Optional[int] = None,
    landsize: Optional[float] = None,
    building_area: Optional[float] = None,
    house_age: Optional[int] = None,
) -> str:
    """
    Estimate the price of a Melbourne property with the trained Random Forest model.
    Always use this tool for a price estimate. Leave out what the user did not say.

    Args:
        rooms: Number of rooms.
        property_type: 'h' for a house, 'u' for a unit or apartment, 't' for a townhouse.
        suburb: Name of the suburb. Its region and distance are looked up in the data.
        regionname: The region, only when the user names a region and no suburb.
        distance: Distance from the city centre in km, only when the user gives it.
        bedroom2: Number of bedrooms.
        bathroom: Number of bathrooms.
        car: Number of car spaces.
        landsize: Land size in square metres.
        building_area: Building area in square metres.
        house_age: Age of the building in years.
    """
    place = regionname
    typical = {}
    if suburb:
        name = suburb.strip().lower()
        if name in _suburbs().index:
            known = _suburbs().loc[name]
            regionname = known["Regionname"]
            typical = _typical(name, property_type, rooms)
            distance = float(known["Distance"]) if distance is None else distance
            place = (
                f"{suburb.strip().title()}, {regionname}, {distance:g} km from the city"
            )
        elif regionname is None:
            return f"No sales are recorded for {suburb}. Ask the user for the region."
    if regionname is None:
        return "The suburb or the region is missing. Ask the user for it."

    given = {
        "Bathroom": bathroom,
        "Car": car,
        "Landsize": landsize,
        "BuildingArea": building_area,
        "HouseAge": house_age,
    }
    missing = [name for name, value in given.items() if value is None]
    features = {
        **given,
        **{name: typical.get(name) for name in missing},
        "Rooms": rooms,
        "Bedroom2": rooms if bedroom2 is None else bedroom2,
        "Distance": distance,
    }
    # The pipeline fills what is still missing with the median of its training data.
    row = pd.DataFrame([features]).astype(float)
    row["Type"] = property_type
    row["Regionname"] = regionname
    price = max(float(_price_model().predict(row)[0]), 0)

    assumed = [DETAILS[name] for name in missing]
    if distance is None:
        assumed.insert(0, "distance")
    source = "similar properties in the suburb" if typical else "all of Melbourne"
    note = (
        f" Not given, so typical values of {source} were used: {', '.join(assumed)}."
        if assumed
        else ""
    )
    return f"Estimated price: ${price:,.0f} AUD ({place}).{note}"


@tool
def get_market_statistics(regionname: Region) -> str:
    """
    Number of sales, average and median price, and average distance from the city centre
    for one region, from 13,580 sales in 2016 and 2017.
    """
    sales = _sales()
    region = sales[sales["Regionname"] == regionname]
    if region.empty:
        return f"No sales are recorded for {regionname}."
    return (
        f"{regionname}: {len(region):,} sales, "
        f"average price ${region['Price'].mean():,.0f} AUD, "
        f"median price ${region['Price'].median():,.0f} AUD, "
        f"on average {region['Distance'].mean():.1f} km from the city centre."
    )


class TfidfEmbeddings(Embeddings):
    """Word-frequency vectors. Enough for a short report, and free: no key, no download."""

    def __init__(self, texts: List[str]):
        self._vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True)
        self._vectorizer.fit(texts)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._vectorizer.transform(texts).toarray().tolist()

    def embed_query(self, text: str) -> List[float]:
        return self.embed_documents([text])[0]


@lru_cache(maxsize=1)
def _report_index() -> FAISS:
    documents = []
    for name in sorted(os.listdir(REPORT_DIR)):
        if name.endswith(".md"):
            with open(os.path.join(REPORT_DIR, name), encoding="utf-8") as file:
                documents.append(
                    Document(page_content=file.read(), metadata={"source": name})
                )
    splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=150)
    chunks = splitter.split_documents(documents)
    embeddings = TfidfEmbeddings([chunk.page_content for chunk in chunks])
    return FAISS.from_documents(chunks, embeddings)


@tool
def search_knowledge_base(query: str) -> str:
    """
    Search the project report for how the price model was built and how well it performs:
    data, preprocessing, algorithms, R2, MAE and RMSE.
    """
    chunks = _report_index().similarity_search(query, k=3)
    return "\n\n".join(
        f"[{chunk.metadata['source']}]\n{chunk.page_content}" for chunk in chunks
    )


TOOLS = [predict_property_price, get_market_statistics, search_knowledge_base]

SYSTEM_PROMPT = SystemMessage(content="""\
You are Melbourne EstateAI, an assistant for property prices in Melbourne, Australia.

Your tools:
- predict_property_price for every price estimate. Never state an estimate of your own.
- get_market_statistics for questions about prices or sales in a region.
- search_knowledge_base for questions about how you or the price model work.

For an estimate you need the number of rooms, the type, and the suburb or region. Pass a
suburb on as it is; never guess its region. If one of the three is missing, ask for it. Leave out everything else the user did not mention,
and say in your answer which values were assumed.

Use only numbers that a tool returned. Prices are in Australian dollars and are based on
sales from 2016 and 2017, so today's prices are likely to be higher. Say so when you give
an estimate. Answer in a few short sentences.""")


CORRECTION = SystemMessage(
    content="Call a tool first. No tool has returned that price."
)
AMOUNT = re.compile(r"\$\s?\d[\d,.]*")


def _invents_a_price(answer: AIMessage, messages: List[AnyMessage]) -> bool:
    """Whether it names a price although no tool was used for this question."""
    if answer.tool_calls:
        return False
    for message in reversed(messages):
        if isinstance(message, ToolMessage):
            return False
        if isinstance(message, HumanMessage):
            break
    known = " ".join(str(message.content) for message in messages)
    amounts = (amount.rstrip(".,") for amount in AMOUNT.findall(str(answer.content)))
    return any(amount not in known for amount in amounts)


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------
def build_langgraph_agent():
    """The compiled graph: agent -> tools -> agent, until no more tool is needed."""

    def agent_node(state: MessagesState):
        messages = state["messages"]
        try:
            answer = invoke_with_tools([SYSTEM_PROMPT, *messages], TOOLS)
            if _invents_a_price(answer, messages):
                answer = invoke_with_tools(
                    [SYSTEM_PROMPT, *messages, CORRECTION], TOOLS
                )
                if _invents_a_price(answer, messages):
                    answer = AIMessage(
                        content="I could not work out a reliable price for that. Please "
                        "give the number of rooms, the type and the suburb."
                    )
        except AIUnavailableError:
            if not isinstance(messages[-1], ToolMessage):
                raise
            # The result is there already, only the wording is missing.
            answer = AIMessage(content=str(messages[-1].content))
        return {"messages": [answer]}

    def next_step(state: MessagesState) -> Literal["tools", "__end__"]:
        return "tools" if state["messages"][-1].tool_calls else END

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(TOOLS))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", next_step)
    graph.add_edge("tools", "agent")
    return graph.compile()
