"""Interactive terminal CLI for the AI Scholarship Guidance Chatbot."""

from __future__ import annotations

from chatbot.engine import ScholarshipChatbot


def main() -> None:
    bot = ScholarshipChatbot(use_llm=True)
    print("=" * 64)
    print("  ScholarAI — AI Scholarship Guidance Chatbot (CLI Mode)")
    print("  Type 'help' for tips, 'profile' to view profile, 'quit' to exit")
    print("=" * 64)
    print()
    intro = bot.reply("hello")
    print(f"ScholarAI:\n{intro.reply}\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in {"quit", "exit", "q"}:
            farewell = bot.reply("bye")
            print(f"\nScholarAI:\n{farewell.reply}\n")
            break

        response = bot.reply(user_input)
        print(f"\nScholarAI:\n{response.reply}\n")


if __name__ == "__main__":
    main()
