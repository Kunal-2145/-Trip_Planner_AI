

import os
import requests
from dotenv import load_dotenv

load_dotenv()

# .env stores the key as AVI; fall back to the full name if present.
API_KEY = os.getenv("AVIATIONSTACK_API_KEY") or os.getenv("AVI")


def search_flights(query):

    url = "http://api.aviationstack.com/v1/flights"

    params = {
        "access_key": API_KEY,
        "limit": 5
    }

    try:
        response = requests.get(url, params=params, timeout=20)
        response.raise_for_status()
        data = response.json()
    except Exception as exc:
        return f"Could not fetch flights: {exc}"

    flights = []

    if isinstance(data, dict) and "data" in data:

        for flight in data["data"][:5]:

            airline = (flight.get("airline") or {}).get("name", "Unknown")

            departure = (
                flight.get("departure") or {}
            ).get("airport", "Unknown")

            arrival = (
                flight.get("arrival") or {}
            ).get("airport", "Unknown")

            status = flight.get("flight_status", "Unknown")

            flights.append(
                f"""
                    Airline: {airline}
                    Departure: {departure}
                    Arrival: {arrival}
                    Status: {status}
                """
            )

    if flights:
        return "\n".join(flights)

    if isinstance(data, dict) and data.get("error"):
        return f"No flights returned: {data['error']}"

    return "No flights returned."