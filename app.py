import os

from dotenv import load_dotenv
from gigachat import GigaChat
from gigachat.models import Chat, Messages, MessagesRole
import streamlit as st

gigachat_api_key = os.getenv("GIGACHAT_API_KEY", "")
gigachat_model = os.getenv("GIGACHAT_MODEL", "GigaChat-2-Max")
GIGACHAT_SCOPE = os.getenv("GIGACHAT_MODEL", "GIGACHAT_API_B2B")

load_dotenv()


def generate_with_gigachat(prompt, model_name="GigaChat-2-Max"):
    messages = [
        Messages(
            role=MessagesRole.SYSTEM,
            content="Ты очень полезный помощник."
        ),
        Messages(
            role=MessagesRole.USER,
            content=prompt
        )
    ]

    with GigaChat(credentials=gigachat_api_key, scope=GIGACHAT_SCOPE, verify_ssl_certs=False,
                  model=model_name) as giga:
        response = giga.chat(Chat(messages=messages))

    return response.choices[0].message.content.strip()


if __name__ == '__main__':
    st.set_page_config(page_title="LLM Chat App", layout="centered")
    st.title("LLM Chat App")

    user_input = st.text_area("Введите запрос:", height=100)
    if st.button("Сгенерировать"):
        if not user_input:
            st.warning("Пожалуйста, введите запрос.")
        else:
            answer = generate_with_gigachat(user_input, gigachat_model)
            st.subheader("Ответ модели:")
            st.write(answer)
