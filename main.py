from agent import generate_response
import rich
from rich.markdown import Markdown
from uuid import uuid4

def agent_chat():
    print('Welcome top the AI Plant Store assistant! How can i help?')
    thread_id = uuid4()
    print(thread_id)
    while True:
        user_message = input('> ')
        if not user_message:
            print('Goodbye!')
            break
        ai_message = generate_response(user_message, thread_id)
        rich.print(Markdown(ai_message))

if __name__ == '__main__':
    agent_chat()