import requests
from duckduckgo_search import DDGS
from bs4 import BeautifulSoup
from rag_vector import retrieve_context


def rag_search(query: str):
    return retrieve_context(query)


def search_tool(query: str):
    with DDGS() as ddgs:
        results = list(ddgs.text(query, max_results=3))
    return results


def weather_tool(city: str):

    url = f"https://api.open-meteo.com/v1/forecast?latitude=19.07&longitude=72.87&current_weather=true"

    res = requests.get(url).json()

    return res["current_weather"]


def webscrape_tool(url: str):

    html = requests.get(url).text

    soup = BeautifulSoup(html, "html.parser")

    return soup.get_text()[:1000]