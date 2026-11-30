# BÀI 2

# 1. Hàm dùng Đệ quy
def tinh_de_quy(n):
    if n == 1:
        return 1
    else:
        return n**2 + tinh_de_quy(n - 1)
# 2. Hàm dùng Vòng lặp (để so sánh)
def tinh_vong_lap(n):
    tong = 0
    for i in range(1, n + 1):
        tong = tong + (i ** 2)
    return tong
# -------- PHẦN CHẠY CHƯƠNG TRÌNH --------
n = 5
print("Yêu cầu nhập n = 5:")
# Gọi hàm đệ quy
ket_qua_de_quy = tinh_de_quy(n)
print("- Kết quả dùng hàm đệ quy:", ket_qua_de_quy)
# Gọi hàm vòng lặp
ket_qua_vong_lap = tinh_vong_lap(n)
print("- Kết quả dùng hàm vòng lặp:", ket_qua_vong_lap)