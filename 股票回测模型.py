# -*- coding: utf-8 -*-
"""
Created on Fri Sep  5 14:49:24 2025

@author: 16274
"""

# -*- coding: utf-8 -*-
import sys
import os
import datetime as dt
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import backtrader as bt
import tushare as ts
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report

# PyQt5 + Matplotlib
from PyQt5.QtWidgets import (
    QApplication, QWidget, QMainWindow, QLabel, QLineEdit, QPushButton,
    QComboBox, QGridLayout, QVBoxLayout, QHBoxLayout, QTextEdit, QGroupBox,
    QFormLayout, QDoubleSpinBox, QSpinBox, QCheckBox, QSplitter, QFileDialog
)
from PyQt5.QtCore import Qt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.dates as mdates
from matplotlib import pyplot as plt
import mplfinance as mpf
from matplotlib.patches import Rectangle

# ========= 数据获取 =========
def get_tushare_pro():
    ts.set_token('imput your tushare token')
    return ts.pro_api()

def fetch_ohlcv(ts_code: str, start_date: str, end_date: str) -> pd.DataFrame:
    pro = get_tushare_pro()
    df = pro.daily(ts_code=ts_code, start_date=start_date, end_date=end_date)
    if df is None or df.empty:
        raise ValueError(f"未获取到数据: {ts_code} {start_date}-{end_date}")
    df = df.sort_values('trade_date')
    df['trade_date'] = pd.to_datetime(df['trade_date'])
    df.rename(columns={'trade_date': 'datetime', 'vol': 'volume'}, inplace=True)
    df.set_index('datetime', inplace=True)
    df = df[['open', 'high', 'low', 'close', 'volume']]
    df = df.dropna()
    return df

class PandasData_BT(bt.feeds.PandasData):
    params = (
        ('datetime', None),
        ('open', 'open'),
        ('high', 'high'),
        ('low', 'low'),
        ('close', 'close'),
        ('volume', 'volume'),
        ('openinterest', None),
    )

# ========= 策略 =========
class MACDStrategy(bt.Strategy):
    params = dict(fast=12, slow=26, signal=9, stake=1.0, size=100, use_size=True, printlog=False)
    def __init__(self):
        macd = bt.ind.MACD(self.data.close, period_me1=self.p.fast,
                           period_me2=self.p.slow, period_signal=self.p.signal)
        self.macd = macd.macd
        self.signal = macd.signal
        self.crossover = bt.ind.CrossOver(self.macd, self.signal)
        self.order = None
        self.buy_signals = []
        self.sell_signals = []
        
    def next(self):
        if self.order:
            return
        if not self.position and self.crossover > 0:
            self._buy()
        elif self.position and self.crossover < 0:
            self._sell()
            
    def _buy(self):
        if self.p.use_size:
            self.order = self.buy(size=self.p.size)
        else:
            cash = self.broker.getcash() * self.p.stake
            size = int(cash / self.data.close[0])
            if size > 0:
                self.order = self.buy(size=size)
        self.buy_signals.append((self.data.datetime.datetime(0), self.data.close[0]))
        
    def _sell(self):
        self.order = self.close()
        self.sell_signals.append((self.data.datetime.datetime(0), self.data.close[0]))

class PriceChangeStrategy(bt.Strategy):
    params = dict(buy_threshold=0.04, sell_threshold=-0.02, size=100, printlog=False)
    def __init__(self):
        self.pct = bt.ind.PercentChange(self.data.close, period=1)
        self.order = None
        self.buy_signals = []
        self.sell_signals = []
        
    def next(self):
        if self.order:
            return
        if not self.position and self.pct[0] >= self.p.buy_threshold:
            self.order = self.buy(size=self.p.size)
            self.buy_signals.append((self.data.datetime.datetime(0), self.data.close[0]))
        elif self.position and self.pct[0] <= self.p.sell_threshold:
            self.order = self.close()
            self.sell_signals.append((self.data.datetime.datetime(0), self.data.close[0]))

class SmaCrossStrategy(bt.Strategy):
    params = dict(fast=10, slow=30, size=100)
    def __init__(self):
        self.sma_fast = bt.ind.SMA(self.data.close, period=self.p.fast)
        self.sma_slow = bt.ind.SMA(self.data.close, period=self.p.slow)
        self.crossover = bt.ind.CrossOver(self.sma_fast, self.sma_slow)
        self.order = None
        self.buy_signals = []
        self.sell_signals = []
        
    def next(self):
        if self.order:
            return
        if not self.position and self.crossover > 0:
            self.order = self.buy(size=self.p.size)
            self.buy_signals.append((self.data.datetime.datetime(0), self.data.close[0]))
        elif self.position and self.crossover < 0:
            self.order = self.close()
            self.sell_signals.append((self.data.datetime.datetime(0), self.data.close[0]))

class MLClassifierStrategy(bt.Strategy):
    params = dict(model=None, feature_cols=None, threshold=0.5, size=100, printlog=False)
    def __init__(self):
        if self.p.model is None or not self.p.feature_cols:
            raise ValueError("需要提供 model 与 feature_cols")
        self.order = None
        self.buy_signals = []
        self.sell_signals = []
        
        self.df = self.datas[0].p.dataname
        self.predictions = {}
        
        for i in range(1, len(self.df)):
            current_dt = self.df.index[i]
            prev_dt = self.df.index[i-1]
            
            X = self.df.loc[prev_dt:prev_dt][self.p.feature_cols].values
            if np.isnan(X).any():
                continue
                
            try:
                prob_up = self.p.model.predict_proba(X)[0, 1]
                self.predictions[current_dt] = prob_up
            except Exception as e:
                if self.p.printlog:
                    print(f"预测出错: {e}")
    
    def next(self):
        if self.order:
            return
            
        current_dt = self.datas[0].datetime.datetime(0)
        if current_dt not in self.predictions:
            return
            
        prob_up = self.predictions[current_dt]
        
        if not self.position and prob_up >= self.p.threshold:
            self.order = self.buy(size=self.p.size)
            self.buy_signals.append((self.data.datetime.datetime(0), self.data.close[0]))
        elif self.position and prob_up < self.p.threshold:
            self.order = self.close()
            self.sell_signals.append((self.data.datetime.datetime(0), self.data.close[0]))

STRATEGY_REGISTRY = {
    'macd': {'class': MACDStrategy, 'params': ['fast','slow','signal','size','use_size','stake']},
    'price_change': {'class': PriceChangeStrategy, 'params': ['buy_threshold','sell_threshold','size']},
    'sma_cross': {'class': SmaCrossStrategy, 'params': ['fast','slow','size']},
    'ml_classifier': {'class': MLClassifierStrategy, 'params': ['threshold','size','model','feature_cols']},
}

# ========= 特征工程与训练 =========
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    
    out['ret1'] = out['close'].pct_change()
    out['mom5'] = out['close'].pct_change(5)
    out['mom10'] = out['close'].pct_change(10)
    out['ma5'] = out['close'].rolling(5).mean()
    out['ma10'] = out['close'].rolling(10).mean()
    out['ma20'] = out['close'].rolling(20).mean()
    out['ma5_ma20'] = (out['ma5'] - out['ma20']) / out['ma20']
    out['vol_chg'] = out['volume'].pct_change()
    
    delta = out['close'].diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out['rsi14'] = 100 - 100 / (1 + rs)
    
    out['y'] = (out['close'].shift(-1) / out['close'] - 1 > 0).astype(int)
    
    return out

def train_ml_model(df_feat: pd.DataFrame, feature_cols: list, train_ratio: float = 0.7):
    dft = df_feat.dropna(subset=feature_cols + ['y']).copy()
    n = len(dft)
    if n < 100:
        raise ValueError("样本过少，无法训练 ML 模型")
    
    split = int(n * train_ratio)
    train = dft.iloc[:split]
    test = dft.iloc[split:]
    
    X_train = train[feature_cols].values
    y_train = train['y'].values
    X_test = test[feature_cols].values
    y_test = test['y'].values
    
    pipe = Pipeline([('scaler', StandardScaler()),
                     ('clf', LogisticRegression(max_iter=1000, random_state=42))])
    pipe.fit(X_train, y_train)
    
    report = classification_report(y_test, pipe.predict(X_test), digits=3) if len(X_test) else "测试集为空"
    return pipe, report

# ========= Matplotlib 画布 =========
class MplCanvas(FigureCanvas):
    def __init__(self):
        self.fig = Figure(figsize=(8, 6), dpi=100)
        super().__init__(self.fig)

# ========= GUI 主窗口 =========
class BacktestApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("A股回测交互工具 - Backtrader + Sklearn")
        self.resize(1200, 800)

        # 左侧控件
        left = QWidget()
        left_layout = QVBoxLayout(left)

        # 基本配置
        base_group = QGroupBox("基础配置")
        base_form = QFormLayout()
        self.code_edit = QLineEdit("000001.SZ")
        self.start_edit = QLineEdit("20230101")
        self.end_edit = QLineEdit("20231231")
        self.cash_spin = QDoubleSpinBox()
        self.cash_spin.setMaximum(1e10); self.cash_spin.setValue(100000.0); self.cash_spin.setDecimals(2)
        self.comm_spin = QDoubleSpinBox()
        self.comm_spin.setDecimals(6); self.comm_spin.setSingleStep(0.0001); self.comm_spin.setValue(0.0002)
        base_form.addRow("股票代码:", self.code_edit)
        base_form.addRow("开始日期(YYYYMMDD):", self.start_edit)
        base_form.addRow("结束日期(YYYYMMDD):", self.end_edit)
        base_form.addRow("初始资金:", self.cash_spin)
        base_form.addRow("佣金(小数):", self.comm_spin)
        base_group.setLayout(base_form)

        # 策略选择
        strat_group = QGroupBox("策略与参数")
        strat_layout = QVBoxLayout()
        top_row = QHBoxLayout()
        self.strat_combo = QComboBox()
        self.strat_combo.addItems(["macd", "price_change", "sma_cross", "ml_classifier"])
        top_row.addWidget(QLabel("策略:"))
        top_row.addWidget(self.strat_combo)
        strat_layout.addLayout(top_row)

        # 动态参数面板
        self.params_form = QFormLayout()
        self.param_widgets = {}
        strat_layout.addLayout(self.params_form)
        strat_group.setLayout(strat_layout)

        # 运行按钮
        btn_row = QHBoxLayout()
        self.run_btn = QPushButton("运行回测")
        self.run_btn.clicked.connect(self.on_run)
        self.plot_check = QCheckBox("显示图表"); self.plot_check.setChecked(True)
        btn_row.addWidget(self.run_btn)
        btn_row.addWidget(self.plot_check)

        left_layout.addWidget(base_group)
        left_layout.addWidget(strat_group)
        left_layout.addLayout(btn_row)

        # 右侧：图表 + 文本
        right = QWidget()
        right_layout = QVBoxLayout(right)
        self.canvas = MplCanvas()
        self.text = QTextEdit()
        self.text.setReadOnly(True)
        right_layout.addWidget(self.canvas, stretch=3)
        right_layout.addWidget(self.text, stretch=2)

        # 分割器
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        self.setCentralWidget(splitter)

        # 初始化参数控件
        self.update_param_widgets()
        self.strat_combo.currentTextChanged.connect(self.update_param_widgets)

    def update_param_widgets(self):
        # 清空旧控件
        while self.params_form.rowCount():
            self.params_form.removeRow(0)
        self.param_widgets.clear()

        name = self.strat_combo.currentText()
        if name == "macd":
            self.param_widgets['fast'] = self.new_spin("快线周期", 12, 1, 300, int_=True)
            self.param_widgets['slow'] = self.new_spin("慢线周期", 26, 1, 300, int_=True)
            self.param_widgets['signal'] = self.new_spin("信号线", 9, 1, 300, int_=True)
            self.param_widgets['size'] = self.new_spin("下单股数", 100, 1, 1000000, int_=True)
            self.param_widgets['use_size'] = self.new_checkbox("使用固定股数", True)
            self.param_widgets['stake'] = self.new_dspin("资金比例(不用固定股数时)", 1.0, 0.0, 1.0, step=0.1)
        elif name == "price_change":
            self.param_widgets['buy_threshold'] = self.new_dspin("买入阈值(涨幅)", 0.04, -1, 1, step=0.005, decimals=4)
            self.param_widgets['sell_threshold'] = self.new_dspin("卖出阈值(跌幅)", -0.02, -1, 1, step=0.005, decimals=4)
            self.param_widgets['size'] = self.new_spin("下单股数", 100, 1, 1000000, int_=True)
        elif name == "sma_cross":
            self.param_widgets['fast'] = self.new_spin("快均线", 10, 1, 500, int_=True)
            self.param_widgets['slow'] = self.new_spin("慢均线", 30, 1, 500, int_=True)
            self.param_widgets['size'] = self.new_spin("下单股数", 100, 1, 1000000, int_=True)
        elif name == "ml_classifier":
            self.param_widgets['threshold'] = self.new_dspin("买入概率阈值", 0.5, 0.0, 1.0, step=0.05, decimals=2)
            self.param_widgets['size'] = self.new_spin("下单股数", 100, 1, 1000000, int_=True)

        # 加到表单
        for label, widget in self.param_widgets.items():
            pass

    def new_spin(self, label, val, minv, maxv, int_=False):
        wid = QSpinBox() if int_ else QDoubleSpinBox()
        wid.setRange(minv, maxv)
        if isinstance(wid, QDoubleSpinBox):
            wid.setDecimals(2)
        wid.setValue(val)
        self.params_form.addRow(label + ":", wid)
        return wid

    def new_dspin(self, label, val, minv, maxv, step=0.01, decimals=4):
        wid = QDoubleSpinBox()
        wid.setRange(minv, maxv)
        wid.setDecimals(decimals)
        wid.setSingleStep(step)
        wid.setValue(val)
        self.params_form.addRow(label + ":", wid)
        return wid

    def new_checkbox(self, label, checked=True):
        wid = QCheckBox()
        wid.setChecked(checked)
        self.params_form.addRow(label + ":", wid)
        return wid

    def log(self, msg: str):
        self.text.append(msg)
        self.text.ensureCursorVisible()

    def get_params_dict(self):
        name = self.strat_combo.currentText()
        params = {}
        for key, wid in self.param_widgets.items():
            if isinstance(wid, (QSpinBox,)):
                params[key] = int(wid.value())
            elif isinstance(wid, QDoubleSpinBox):
                params[key] = float(wid.value())
            elif isinstance(wid, QCheckBox):
                params[key] = bool(wid.isChecked())
        return name, params

    def plot_backtest_results(self, cerebro, strategy, df):
        # Clear the canvas
        self.canvas.fig.clear()
        
        # 关键修改：从自定义分析器获取逐根K线的资金数据
        equity_tracker = strategy.analyzers.equity_tracker.get_analysis()
        equity_dates = equity_tracker['dates']  # 每根K线的日期
        equity_values = equity_tracker['equity']  # 每根K线的资金值
        
        # Create subplots
        ax1 = self.canvas.fig.add_subplot(311)
        ax2 = self.canvas.fig.add_subplot(312)
        ax3 = self.canvas.fig.add_subplot(313)
        
        # Plot candlestick chart
        mpf.plot(df, type='candle', style='charles', ax=ax1, volume=ax2, returnfig=False)
        
        # Mark buy and sell signals
        if hasattr(strategy, 'buy_signals') and strategy.buy_signals:
            buy_dates = [signal[0] for signal in strategy.buy_signals]
            buy_prices = [signal[1] for signal in strategy.buy_signals]
            ax1.scatter(buy_dates, buy_prices, color='green', marker='^', s=100, label='Buy', zorder=5)
        
        if hasattr(strategy, 'sell_signals') and strategy.sell_signals:
            sell_dates = [signal[0] for signal in strategy.sell_signals]
            sell_prices = [signal[1] for signal in strategy.sell_signals]
            ax1.scatter(sell_dates, sell_prices, color='red', marker='v', s=100, label='Sell', zorder=5)
        
        ax1.set_title('K线图与交易信号')
        ax1.legend()
        
        # Plot equity curve（使用逐根K线的资金数据，长度匹配）
        ax3.plot(equity_dates, equity_values, label='Equity Curve', linewidth=1, color='blue')
        ax3.set_title('资金曲线')
        ax3.legend()
        ax3.grid(True)
        
        # Format x-axis
        for ax in [ax1, ax2, ax3]:
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
            ax.xaxis.set_major_locator(mdates.MonthLocator())
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
        
        # Adjust layout
        self.canvas.fig.tight_layout()
        
        # Draw the canvas
        self.canvas.draw()

    def on_run(self):
        try:
            ts_code = self.code_edit.text().strip()
            start_date = self.start_edit.text().strip()
            end_date = self.end_edit.text().strip()
            cash = float(self.cash_spin.value())
            commission = float(self.comm_spin.value())
            strat_name, strat_params = self.get_params_dict()
            plot_enabled = self.plot_check.isChecked()

            self.text.clear()
            self.log(f"开始回测: {ts_code} {start_date} - {end_date} 策略: {strat_name}")
            df = fetch_ohlcv(ts_code, start_date, end_date)
            self.log(f"获取到 {len(df)} 条K线: {df.index.min().date()} -> {df.index.max().date()}")

            # 关键修改：新增资金跟踪分析器
            class EquityTracker(bt.Analyzer):
                def __init__(self):
                    self.equity = []  # 存储每根K线的资金值
                    self.dates = []   # 存储对应日期

                def next(self):
                    # 逐根K线记录资金和日期
                    self.equity.append(self.strategy.broker.get_value())
                    self.dates.append(self.data.datetime.datetime(0))

                def get_analysis(self):
                    return {'dates': self.dates, 'equity': self.equity}

            cerebro = bt.Cerebro()
            cerebro.broker.setcash(cash)
            cerebro.broker.setcommission(commission=commission)
            cerebro.addanalyzer(bt.analyzers.Returns, _name='returns')
            cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name='sharpe', riskfreerate=0.0)
            cerebro.addanalyzer(bt.analyzers.DrawDown, _name='drawdown')
            cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name='trades')
            cerebro.addanalyzer(EquityTracker, _name='equity_tracker')  # 添加资金跟踪分析器

            # 数据与策略
            if strat_name == 'ml_classifier':
                df_feat = build_features(df)
                feature_cols = ['ret1','mom5','mom10','ma5_ma20','vol_chg','rsi14']
                
                split_idx = int(len(df_feat) * 0.7)
                train_df = df_feat.iloc[:split_idx]
                test_df = df_feat.iloc[split_idx:]
                
                model, report = train_ml_model(train_df, feature_cols, train_ratio=1.0)
                self.log("ML 模型训练报告:")
                for line in report.splitlines():
                    self.log(line)
                
                strat_params['model'] = model
                strat_params['feature_cols'] = feature_cols
                
                data = PandasData_BT(dataname=test_df[['open','high','low','close','volume']])
                data.p.dataname = test_df
                df_for_plot = test_df
            else:
                data = PandasData_BT(dataname=df)
                df_for_plot = df

            cerebro.adddata(data)
            StratClass = STRATEGY_REGISTRY[strat_name]['class']
            cerebro.addstrategy(StratClass, **strat_params)

            self.log(f"初始资金: {cerebro.broker.getvalue():.2f}")
            results = cerebro.run()
            self.log(f"最终资金: {cerebro.broker.getvalue():.2f}")

            strat = results[0]
            returns = strat.analyzers.returns.get_analysis()
            sharpe = strat.analyzers.sharpe.get_analysis()
            drawdown = strat.analyzers.drawdown.get_analysis()
            trades = strat.analyzers.trades.get_analysis()

            def safe_get(d, *keys, default=np.nan):
                cur = d
                for k in keys:
                    if cur is None:
                        return default
                    if isinstance(cur, dict):
                        cur = cur.get(k, default)
                    else:
                        return default
                return cur

            self.log("========== 回测结果 ==========")
            self.log(f"累计回报率: {safe_get(returns, 'rtot', default=0):.2%}")
            rnorm100 = safe_get(returns, 'rnorm100', default=np.nan)
            self.log(f"年化回报率: {rnorm100 if pd.isna(rnorm100) else round(rnorm100,2)}%")
            self.log(f"夏普比率: {safe_get(sharpe, 'sharperatio', default=np.nan)}")
            mdd = safe_get(drawdown, 'max', 'drawdown', default=np.nan)
            self.log(f"最大回撤: {mdd/100:.2%}" if isinstance(mdd,(int,float)) else f"最大回撤: {mdd}")
            if isinstance(trades, dict) and 'total' in trades:
                total = safe_get(trades, 'total', 'total', default=0)
                won = safe_get(trades, 'won', 'total', default=0)
                lost = safe_get(trades, 'lost', 'total', default=0)
                self.log(f"总交易次数: {total}, 盈利: {won}, 亏损: {lost}, 胜率: {(won/total):.2%}" if total else "无交易")

            # 绘图
            if plot_enabled:
                self.plot_backtest_results(cerebro, strat, df_for_plot)
                self.log("图表已更新")

        except Exception as e:
            self.log(f"[错误] {e}")
            import traceback
            self.log(traceback.format_exc())

def main():
    app = QApplication(sys.argv)
    win = BacktestApp()
    win.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()