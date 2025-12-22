.venv文件夹下放了修改过的peft，transformers两个库，增加了MOE的Lora训练代码，主要修改了：
.venv\peft\tuners\lora\config.py
.venv\peft\tuners\lora\layer.py
.venv\transformers\models\t5\modeling_t5.py

2025/12/22
更新了代码，能够通过开关实现消融试验，debug了ubuntu下loss=NaN问题（ubuntu初始化ts_embedding层使用脏内存，10^28导致NaN，加了一步初始化）
