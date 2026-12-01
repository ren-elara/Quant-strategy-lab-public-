"""Class08-N1 frozen hourly pullback signals, separate from legacy plugin08.

All indices below are observation AVAILABILITY times, not candle-open labels.
No strategy state depends on fills, costs, health or future observations.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from indicators.causal import atr, ema
from indicators.regime import classify_regime

def completed_hours(minute, as_of=None):
    if minute.empty: return minute.copy()
    idx=minute.index
    if idx.tz is None or not idx.is_monotonic_increasing or idx.has_duplicates:
        raise ValueError('Require unique increasing UTC minute input')
    if len(idx)>1 and not np.all(np.diff(idx.as_unit('ns').asi8)==60_000_000_000):
        raise ValueError('Missing/off-grid minute')
    if np.any(idx.as_unit('ns').asi8%60_000_000_000): raise ValueError('Off-grid minute')
    as_of=pd.Timestamp(as_of) if as_of is not None else idx[-1]+pd.Timedelta(minutes=1)
    known=minute.loc[idx+pd.Timedelta(minutes=1)<=as_of]
    grouped=known.resample('h',origin='start_day',closed='left',label='left')
    h=grouped.agg({'Open':'first','High':'max','Low':'min','Close':'last','Volume':'sum'})
    counts=grouped.Close.count()
    h=h.loc[(counts==60)&(h.index+pd.Timedelta(hours=1)<=as_of)]
    return h

def features(hourly, fast=20, slow=50):
    if not 0<fast<slow: raise ValueError('EMA lengths must be ordered')
    out=hourly.copy()
    out['ema_fast']=ema(out.Close,fast);out['ema_slow']=ema(out.Close,slow)
    out['atr']=atr(out.High,out.Low,out.Close,14)
    out['slope3']=out.ema_fast-out.ema_fast.shift(3)
    out['ready']=out[['ema_fast','ema_slow','atr']].notna().all(axis=1)&out.atr.gt(0)
    out['direction']=np.where(out.ready,np.sign(out.ema_fast-out.ema_slow),0).astype('int8')
    out['pullback']=np.where((out.direction==1)&(out.Low<=out.ema_fast)&(out.Close>out.ema_fast),1,
        np.where((out.direction==-1)&(out.High>=out.ema_fast)&(out.Close<out.ema_fast),-1,0)).astype('int8')
    regime=classify_regime(hourly.High,hourly.Low,hourly.Close)
    out=out.join(regime)
    out.index=out.index+pd.Timedelta(hours=1);out.index.name='available_at'
    return out

EVENT_COLUMNS=['entry','setup_time','setup_id','direction','signal_atr','anchor_high','anchor_low',
    'wait_hours','regime','vol_percentile','adx','ema_fast','ema_slow','slope3','signal_close']

def schedule(feat,arm,start,end):
    if arm not in ('A_pullback_trend','B_pullback_strongtrend','C_breakout_pullback'):
        raise ValueError('Unknown arm')
    start,end=pd.Timestamp(start),pd.Timestamp(end)
    events=[];traces=[];pending=None
    for t,row in feat.loc[(feat.index>=start)&(feat.index<end)].iterrows():
        d=int(row.direction);p=int(row.pullback);signal=0;status='';ignored=False
        anchor=None
        if arm.startswith('A_'):
            signal=p
        elif arm.startswith('B_'):
            signal=p if p and np.isfinite(row.slope3) and p*row.slope3>0 else 0
        else:
            had_pending=pending is not None
            if had_pending:
                age=(t-pending['setup_time']).total_seconds()/3600
                if d!=pending['direction']:
                    status='invalidated-direction';pending=None
                elif age>8:
                    status='expired';pending=None
                elif age>0 and (row.Close>pending['anchor_high'] if d>0 else row.Close<pending['anchor_low']):
                    signal=d;anchor=pending;pending=None;status='confirmed'
                elif age>=8:
                    status='expired';pending=None
                ignored=bool(p)
            elif p:
                pending=dict(setup_time=t,setup_id=t.isoformat()+'_'+str(p),direction=p,
                    anchor_high=float(row.High),anchor_low=float(row.Low))
                status='created'
        if signal:
            a=anchor or dict(setup_time=t,setup_id=t.isoformat()+'_'+str(signal),
                anchor_high=float(row.High),anchor_low=float(row.Low))
            events.append(dict(entry=t,setup_time=a['setup_time'],setup_id=a['setup_id'],direction=signal,
                signal_atr=float(row.atr),anchor_high=a['anchor_high'],anchor_low=a['anchor_low'],
                wait_hours=(t-a['setup_time']).total_seconds()/3600,
                regime=str(row.regime) if pd.notna(row.regime) else 'unknown',
                vol_percentile=float(row.vol_percentile),adx=float(row.adx),ema_fast=float(row.ema_fast),
                ema_slow=float(row.ema_slow),slope3=float(row.slope3),signal_close=float(row.Close)))
        traces.append(dict(available_at=t,direction=d,pullback=p,signal=signal,status=status,
            ignored_pullback=ignored,pending_id=pending['setup_id'] if pending else '',
            pending_direction=pending['direction'] if pending else 0))
    return pd.DataFrame(events,columns=EVENT_COLUMNS),pd.DataFrame(traces)
