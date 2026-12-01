# 获取历史五连板个股及其首板数据【AI量化交易P162】

import tushare as ts #pip install tushare -i https://pypi.tuna.tsinghua.edu.cn/simple
import pandas  as pd
from datetime import datetime,timedelta
import numpy as np
from sklearn.ensemble import RandomForestRegressor  #pip install scikit-learn -i https://pypi.tuna.tsinghua.edu.cn/simple/
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor #pip install XGBoost -i https://pypi.tuna.tsinghua.edu.cn/simple/
import matplotlib.pyplot as plt # pip install matplotlib  -i https://pypi.tuna.tsinghua.edu.cn/simple

#设置参数
CODE = ('600428.SH')
startDate = "20260101"
endDate   = "20261102"
baseDate  = "20261008"
nDays     = 10

# 不限制最大列数
pd.set_option('display.max_columns', None)
# 不限制最大行数（可选）
pd.set_option('display.max_rows', None)
# 不限制列宽，不换行省略（可选）
pd.set_option('display.width', None)
# 不限制单元格内容长度（可选）
pd.set_option('display.max_colwidth', None)


def get_moneyflow(ts_code, start_date, end_date):
    """获取个股资金流向数据"""
    df = pro.moneyflow(
        ts_code=ts_code,
        start_date=start_date,
        end_date=end_date,
        fields="ts_code,trade_date,buy_sm_amount,sell_sm_amount,"
               "buy_md_amount,sell_md_amount,buy_lg_amount,sell_lg_amount,"
               "buy_elg_amount,sell_elg_amount,net_mf_amount"
    )
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df = df.sort_values("trade_date").reset_index(drop=True)
    return df

def build_moneyflow_factors(df):
    """构建资金流因子"""
    # 1. 估算当日成交额
    # moneyflow 接口不直接返回成交额，这里用各档买卖金额之和近似
    buy_cols = ["buy_sm_amount", "buy_md_amount", "buy_lg_amount", "buy_elg_amount"]
    sell_cols = ["sell_sm_amount", "sell_md_amount", "sell_lg_amount", "sell_elg_amount"]

    df["total_buy"] = round(df[buy_cols].sum(axis=1),4)
    df["total_sell"] = round(df[sell_cols].sum(axis=1),4)
    df["est_turnover"] = df["total_buy"] + df["total_sell"]

    # 2. 净流入率：避免大盘股绝对金额天然更大
    df["mf_rate"] = round(df["net_mf_amount"] / df["est_turnover"],4)

    # 3. 多日累计净流入
    df["mf_cum_3d"] = round(df["net_mf_amount"].rolling(3).sum(),4)
    df["mf_cum_5d"] = round(df["net_mf_amount"].rolling(5).sum(),4)
    df["mf_rate_cum_5d"] = round(df["mf_rate"].rolling(5).sum(),4)

    # 4. 大单/特大单净流入
    df["lg_net"] = df["buy_lg_amount"] - df["sell_lg_amount"]
    df["elg_net"] = df["buy_elg_amount"] - df["sell_elg_amount"]
    df["big_money_net"] = df["lg_net"] + df["elg_net"]

    # 5. 大单占比：判断是否由大资金主导
    df["big_money_ratio"] = round(df["big_money_net"] / df["est_turnover"],4)

    # 6.量价相关系数
    df['corr_vol_price'] = round(df['vol'].rolling(10).corr(df['close']),4)

    return df

#计算基础特征S
def calc_features(df):
    #换手率
    df['turnover_rate'] = round(df['vol']/(df['float_share']*100000),4) # 百分比：换手率1%则为1
    # #振幅
    df['amplitude'] =round(100*((df['high'] - df['low'])/df['pre_close']),4)
    # #量比
    df['volume_ratio'] = round(df['vol']/df['vol'].rolling(5).mean(),4)
    # #收盘价与均价偏离度
    df['avg_price'] = round(df['amount']/df['vol'],4)
    df['close_bias'] = round((df['close']-df['avg_price'])/df['avg_price'],4)
    # #价格波动率
    df['volatility'] = round(df['close'].rolling(10).std(),4)
    return df
# #设计衍生因子【分分钟级数据】
#
# #尾盘拉升强度 = 收盘前5分钟成交量占比*价格偏离度
# def tail_strength(minute_df):
#     last5 = minute_df.tail(5)
#     total_vol = minute_df['vol'].sum()
#     last5_vol = last5['vol'].sum()
#     close_bias= (last5['close'].iloc[-1] - minute_df['close'].mean()) / minute_df['close'].mean()
#     return (last5_vol/total_vol) * close_bias
#
# #异动交易占比
# def abnormal_vol_ratio(minute_df):
#     max5min_vol = minute_df['vol'].rolling(5).sum().max()
#     total_vol = minute_df['vol'].sum()
#     return max5min_vol/total_vol
#
# #大单净流入率
# def net_big_order_rate(df):
#     return (df['big_order_buy'] - df['big_order_sell'])/df['amount']

def cal_future_return(df, sk_code,base_date,end_date,n_days):
    """简单信号规则示例"""
    df["future_return"] = 0

    df = pro.daily(
        ts_code=sk_code,
        start_date=base_date,
        end_date=end_date,
        fields='ts_code,trade_date,close'
    )

    if df.empty:
        print('无行情数据')
    else:
        df = df.sort_values('trade_date').reset_index(drop=True)

        # 找到基准日位置
        base_idx = df.index[df['trade_date'] == base_date]

        if len(base_idx) == 0:
            print('基准日无交易数据')
        else:
            i = base_idx[0]
            target_idx = i + n_days

            if target_idx >= len(df):
                print('尚未到达第10个交易日')
            else:
                base_close = df.iloc[i]['close']
                target_close = df.iloc[target_idx]['close']

                df["future_return"] = target_close / base_close - 1
                print('',df.iloc[i]['ts_code'])
                print('基准日:', df.iloc[i]['trade_date'])
                print('基准收盘价:', base_close)
                print('第10个交易日:', df.iloc[target_idx]['trade_date'])
                print('第10个交易日收盘价:', target_close)
                print('10日后涨幅:', round(df["future_return"] * 100, 4), '%')

    return df

if __name__ == "__main__":
    ts.set_token('my token')
    pro = ts.pro_api()

    #获取某只股票的日线数据
    df = pro.daily(ts_code=CODE,start_date=startDate,end_date=endDate)
    df = df.sort_values('trade_date').reset_index(drop=True)
    df1 = pro.bak_basic(ts_code=CODE)
    df1 = df1.sort_values('trade_date').reset_index(drop=True)
    df  = pd.merge(df,df1,on=['ts_code','trade_date'],how='left',suffixes=('_df','_df1'))

    # print(df[['trade_date','ts_code','name','float_share']])
    # exit()

    #获取个股资金流向数据
    df2 = pro.moneyflow(ts_code=CODE,start_date=startDate,end_date=endDate)
    df  = pd.merge(df,df2,on=['ts_code','trade_date'],how='left',suffixes=('_df','_df2'))
    df  = build_moneyflow_factors(df)  ##计算资金流因子
    # print(df[['trade_date','ts_code','name','float_share','net_mf_amount',
    #           'big_money_ratio','corr_vol_price']].tail(20))
    # exit()
    df = calc_features(df) ##计算基础因子
    # print(df[['trade_date','ts_code','name','float_share','turnover_rate','amplitude',
    #           'volume_ratio','close_bias','volatility','net_mf_amount','big_money_ratio','corr_vol_price']].tail(20))
    # exit()

    #特征重要性排序
    #假设df已经包含了所有特征和目标变量 'future_return'
    print(df[['trade_date', 'ts_code', 'name', 'turnover_rate', 'amplitude',
              'volume_ratio', 'close_bias', 'volatility', 'net_mf_amount', 'big_money_ratio', 'corr_vol_price']].tail(20))
    exit()

    df = cal_future_return(df, CODE, baseDate, endDate, nDays)

    print(df[['trade_date','ts_code','name','float_share','turnover_rate','amplitude',
              'volume_ratio','close_bias','volatility','net_mf_amount','big_money_ratio','corr_vol_price','future_return']].tail(20))
    exit()

    features = ['turnover_rate','amplitude','volume_ratio','close_bias','volatility',
                'net_mf_amount','big_money_ratio','corr_vol_price']
    X = df[features].fillna(0)

    y = df['future_return']


    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,shuffle=False)



    #算法用随机森林
    rf = RandomForestRegressor(n_estimators=100,random_state=42)
    rf.fit(X_train,y_train)
    rf_importances = rf.feature_importances_

    #算法用XGBoost
    xgb = XGBRegressor(n_estimators=100,random_state=42)
    xgb.fit(X_train,y_train)
    xgb_importances = xgb.feature_importances_

    #输出特征重要性排序
    importances = pd.DataFrame({
        'feature' : features,
        'RF_importance' : rf_importances,
        'XGB_importance' : xgb_importances
    }).sort_values('XGB_importance',ascending=False)
    print(importances)
    exit()

    #可视化呈现
    importances.set_index('feature')[['RF_importance','XGB_importance']].plot(kind='barh',figsize=(10,6))
    plt.title('Feature Importance (RF vs XGBoost)')
    plt.xlabel('Importance')
    plt.show()


