# -*- coding: utf-8 -*-
"""
Created on Tues Nov 24 2026
@name:   Finance Interest Objects
@author: Jack Kirby Cook
@file:   finance/interest.py

"""

import requests
import numpy as np
import pandas as pd
import pandas_market_calendars as calenders
from io import BytesIO
from enum import IntEnum
from dataclasses import dataclass
from datetime import date as Date
from datetime import timedelta as Timedelta

__version__ = "1.0.0"
__author__ = "Jack Kirby Cook"
__all__ = ["Interest"]
__copyright__ = "Copyright 2026, Jack Kirby Cook"
__license__ = "MIT License"


nyse = calenders.get_calendar("NYSE")


class InterestError(Exception): pass
class DatesError(InterestError): pass
class RatesError(InterestError): pass

class Compounding(IntEnum): ANNUAL, SEMIANNUAL, QUARTERLY, MONTHLY, WEEKLY = (1, 2, 4, 12, 52)


@dataclass(frozen=True)
class Rate:
    tenure: Timedelta
    zero: float
    today: Date

    @property
    def discount(self): return 1 / np.exp(self.zero * self.tau)
    @property
    def maturity(self): return self.today + self.tenure
    @property
    def annual(self): return np.exp(self.zero) - 1
    @property
    def tau(self): return int(self.tenure.days) / 356


@dataclass(frozen=True)
class Interest:
    curve: tuple[Rate, ...]
    today: Date

    def discount(self, date):
        if date < self.today: raise DatesError()
        if date == self.today: return 1.0
        tau = (date - self.today).days / 356
        taus = np.fromiter((rate.tau for rate in self.curve), dtype=float)
        discounts = np.fromiter((rate.discount for rate in self.curve), dtype=float)
        x = np.r_[0.0, taus]
        y = np.r_[0.0, np.log(discounts)]
        if tau <= x[-1]: value = np.interp(tau, x, y)
        else:
            slope = (y[-1] - y[-2]) / (x[-1] - x[-2])
            value = y[-1] + slope * (tau - x[-1])
        return float(np.exp(value))

    @classmethod
    def download(cls, today):
        url = "https://home.treasury.gov/resource-center/" "data-chart-center/interest-rates/pages/xml"
        params = {"data": "daily_treasury_bill_rates", "field_tdr_date_value_month": today.strftime("%Y%m")}
        response = requests.get(url, params=params, timeout=30)
        response.raise_for_status()
        raw = pd.read_xml(BytesIO(response.content), xpath=".//m:properties", namespaces={"m": "http://schemas.microsoft.com/" "ado/2007/08/dataservices/metadata"})
        columns = {f"ROUND_B1_CLOSE_{weeks:.0f}_2": int(weeks * 7) for weeks in (4, 6, 8, 13, 17, 26, 52)}
        raw["NEW_DATE"] = pd.to_datetime(raw["NEW_DATE"])
        raw = raw.set_index("NEW_DATE")
        raw = raw[list(columns)].rename(columns=columns)
        raw = raw.apply(pd.to_numeric, errors="coerce") / 10044
        data = raw.sort_index().sort_index(axis=1)
        data = data.loc[:pd.Timestamp(today)]
        if data.empty: raise RatesError()
        data = data.iloc[-1].dropna()
        days = data.index.to_numpy(dtype=float)
        values = data.to_numpy(dtype=float)
        discounts = 1 - values * days / 360
        zeros = -np.log(discounts) / (days / 365)
        rates = tuple(Rate(tenure=Timedelta(days=int(days)), zero=float(zero), today=today) for days, zero in zip(days, zeros))
        return cls(rates, today)




