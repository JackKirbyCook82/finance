# -*- coding: utf-8 -*-
"""
Created on Sat Nov 28 2026
@name:   Dividend Objects
@author: Jack Kirby Cook
@file:   finance/dividends.py

"""

import pandas as pd
import pandas_market_calendars as calender
from enum import IntEnum
from dataclasses import dataclass
from datetime import date as Date
from abc import ABC, ABCMeta, abstractmethod

from finance.interest import Interest
from support.meta import RegistryMeta

__version__ = "1.0.0"
__author__ = "Jack Kirby Cook"
__all__ = ["Dividends", "Dividend"]
__copyright__ = "Copyright 2026, Jack Kirby Cook"
__license__ = "MIT License"


nyse = calender.get_calendar("NYSE")


class DividendError(Exception): pass
class ArbitrageError(DividendError): pass
class DatesError(DividendError): pass

class Frequency(IntEnum): ANNUAL, SEMIANNUAL, QUARTERLY, MONTHLY, WEEKLY = (1, 2, 4, 12, 52)


@dataclass(frozen=True)
class Dates:
    ex: Date; pay: Date

    def __post_init__(self):
        if self.pay < self.ex: raise DatesError()


@dataclass(frozen=True)
class Dividend:
    dates: Dates; amount: float


class DividendsMeta(RegistryMeta, ABCMeta):
    def __init__(cls, *args, **kwargs):
        frequency = kwargs.get("frequency", getattr(cls, "frequency", None))
        ticker = kwargs.get("ticker", getattr(cls, "ticker", None))
        super().__init__(*args, register=ticker, **kwargs)
        cls.frequency = frequency
        cls.ticker = ticker


@dataclass(frozen=True)
class Dividends(ABC, metaclass=DividendsMeta):
    schedule: tuple[Dividend, ...]
    interest: Interest
    today: Date

    def forward(self, spot, date):
        dividends = self.present(date)
        discount = self.interest.discount(date)
        if spot <= dividends: raise ArbitrageError()
        return (spot - dividends) / discount

    def present(self, date):
        function = lambda dividend: dividend.amount * self.interest.discount(dividend.date.pay)
        return sum(function(dividend) for dividend in self.schedule if self.today < dividend.dates.ex <= date)

    @classmethod
    def create(cls, today, start, stop, /, amount, interest):
        schedule = tuple(Dividend(dates, amount) for dates in cls.dates(start, stop))
        return cls(schedule, interest, today)

    @classmethod
    @abstractmethod
    def dates(cls, start, stop): pass


class SPYDividends(Dividends, ticker="SPY", frequency=Frequency.QUARTERLY):
    @classmethod
    def dates(cls, start, stop):
        start = pd.Timestamp(start).normalize()
        stop = pd.Timestamp(stop).normalize()
        for quarter in pd.period_range(start, stop, freq="Q"):
            month = pd.Timestamp(quarter.year, quarter.quarter * 3, 1)
            exdate = month + pd.offsets.WeekOfMonth(week=2, weekday=4)
            exdate = nyse.valid_days(exdate - pd.Timedelta(days=7), exdate)[-1].tz_localize(None)
            if not start <= exdate <= stop: continue
            paystart = month + pd.offsets.MonthBegin(1)
            paystop = paystart + pd.offsets.MonthEnd(0)
            paydate = nyse.valid_days(paystart, paystop)[-1].tz_localize(None)
            yield Dates(exdate.date(), paydate.date())



