# -*- coding: utf-8 -*-
"""
Created on Sat Nov 28 2026
@name:   Dividend Objects
@author: Jack Kirby Cook
@file:   finance/carry.py

"""

from dataclasses import dataclass
from datetime import date as Date

from finance.dividends import Dividend
from finance.interest import Interest

__version__ = "1.0.0"
__author__ = "Jack Kirby Cook"
__all__ = ["Carry"]
__copyright__ = "Copyright 2026, Jack Kirby Cook"
__license__ = "MIT License"


class CarryError(Exception): pass
class ArbitrageError(CarryError): pass


@dataclass(frozen=True)
class Carry:
    dividends: tuple[Dividend]
    interest: Interest
    today: Date

    def prepaid(self, spot, date):
        value = spot - self.present(date)
        if value <= 0: raise ArbitrageError()
        return value

    def present(self, date):
        function = lambda dividend: dividend.amount * self.interest.discount(dividend.date.pay)
        return sum(function(dividend) for dividend in self.dividends if self.today < dividend.dates.ex <= date)

    def forward(self, spot, date):
        return self.prepaid(spot, date) / self.interest.discount(date)



