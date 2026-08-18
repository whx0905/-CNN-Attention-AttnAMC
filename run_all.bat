@echo off
chcp 65001 >nul
echo 🚀 开始全自动 AMC 多架构基线对标测试...
echo ==================================================

echo [1/3] 正在训练并评估 CNN1D...
python train.py --config configs/cnn1d.yaml
echo CNN1D 训练结束，请稍后手动执行 evaluate.py 评估。
echo --------------------------------------------------

echo [2/3] 正在训练并评估 CNN-LSTM...
python train.py --config configs/cnn_lstm.yaml
echo CNN-LSTM 训练结束，请稍后手动执行 evaluate.py 评估。
echo --------------------------------------------------

echo [3/3] 正在训练并评估 ResNet1D...
python train.py --config configs/resnet1d.yaml
echo ResNet1D 训练结束，请稍后手动执行 evaluate.py 评估。
echo --------------------------------------------------

echo 🎉 所有基线模型训练流已执行完毕！
pause