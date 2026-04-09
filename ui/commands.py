from services.mock_analyzer import Provider

GLOBAL_COMMANDS = {
    "/home",
    "/saved",
    "/claude",
    "/gpt",
    "/gemini",
    "/help",
    "/back",
    "/exit",
}

PROVIDER_COMMANDS = {
    "/claude": Provider.CLAUDE,
    "/gpt": Provider.GPT,
    "/gemini": Provider.GEMINI,
}

