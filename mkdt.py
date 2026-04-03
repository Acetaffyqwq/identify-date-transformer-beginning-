import random
from datetime import date, timedelta


# 1. 定义一个辅助函数，用来生成带有 st, nd, rd, th 的日期（如 21st）
def get_ordinal(n):
    if 11 <= (n % 100) <= 13:
        return str(n) + "th"
    return str(n) + {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")


# 2. 定义随机生成日期的函数
def generate_random_date(start_year=1950, end_year=2050):
    start_date = date(start_year, 1, 1)
    end_date = date(end_year, 12, 31)
    time_between_dates = end_date - start_date
    random_number_of_days = random.randrange(time_between_dates.days)
    return start_date + timedelta(days=random_number_of_days)


def generate_diverse_date(dt):
    fmts = [
        "%d/%m/%Y",
        "%Y-%m-%d",
        "%B %d, %Y",
        "%b %d %Y",
        "%Y %B %d",
        "%d %b %Y",
        "%Y年%m月%d日",
    ]
    # 随机选择一种格式
    raw = dt.strftime(random.choice(fmts))

    # 随机替换日期后缀
    if random.random() > 0.5:
        day = dt.day
        suffix = get_ordinal(day)  # 1st, 2nd...
        raw = raw.replace(dt.strftime("%d"), suffix)

    # 随机调整大小写
    if random.random() > 0.5:
        raw = raw.lower()
    elif random.random() > 0.5:
        raw = raw.upper()

    return raw


# 3. 生成数据集的核心逻辑
def create_dataset(num_samples):
    dataset = []

    for _ in range(num_samples):
        # 随机获取一个日期对象
        dt = generate_random_date()

        # 随机挑一种作为模型的输入
        input_date = generate_diverse_date(dt)

        # 标准格式永远是 YYYY-MM-DD 作为目标输出
        target_date = dt.strftime("%Y-%m-%d")

        dataset.append((input_date, target_date))

    return dataset


if __name__ == "__main__":
    NUM_SAMPLES = 10000
    data = create_dataset(NUM_SAMPLES)

    print("生成的数据样例 (输入 -> 输出):")
    for i in range(10):
        print(f"{data[i][0]:<25} -> {data[i][1]}")
