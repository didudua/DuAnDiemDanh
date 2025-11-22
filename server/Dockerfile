FROM python:3.10-slim

WORKDIR /app

# CÀI ĐẶT THƯ VIỆN HỆ THỐNG
RUN apt-get update && apt-get install -y libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

# 🔥 THÊM TIMEZONE VIỆT NAM (GMT+7)
RUN ln -sf /usr/share/zoneinfo/Asia/Ho_Chi_Minh /etc/localtime
ENV TZ=Asia/Ho_Chi_Minh

COPY requirements.txt .
RUN pip install --default-timeout=1000 --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 5000

CMD ["python", "api.py"]
