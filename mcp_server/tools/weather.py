import httpx


async def fetch_weather(city: str) -> dict:
    async with httpx.AsyncClient(timeout=15.0) as client:
        # Convert city name to coordinates
        geo_response = await client.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={
                "name": city,
                "count": 1,
                "language": "en",
                "format": "json"
            }
        )

        geo_response.raise_for_status()

        locations = geo_response.json().get("results", [])

        if not locations:
            raise ValueError(f"City not found: {city}")

        location = locations[0]

        # Retrieve current weather
        weather_response = await client.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": location["latitude"],
                "longitude": location["longitude"],
                "current": (
                    "temperature_2m,"
                    "relative_humidity_2m,"
                    "wind_speed_10m"
                ),
                "timezone": "auto"
            }
        )

        weather_response.raise_for_status()

        data = weather_response.json()

        return {
            "city": location["name"],
            "country": location.get("country"),
            "current": data["current"],
            "units": data["current_units"]
        }