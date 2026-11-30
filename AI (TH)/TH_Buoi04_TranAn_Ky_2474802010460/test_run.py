from openai import OpenAI

# Khởi tạo client kết nối qua OmniRoute
client = OpenAI(
    base_url="http://localhost:20128/v1", 
    api_key="sk-77e7c...846f" # Dán toàn bộ khóa Padna của bạn vào đây
)

# Gửi yêu cầu tới mô hình Kimi (Moonshot)
response = client.chat.completions.create(
    model="moonshot-v1-8k", 
    messages=[
        {"role": "user", "content": "Xin chào, hãy giới thiệu ngắn gọn về bạn bằng tiếng Việt."}
    ]
)

print(response.choices[0].message.content)