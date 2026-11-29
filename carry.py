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
class ArbitrageError(Exception): pass


@dataclass(frozen=True)
class Carry:
    dividends: tuple[Dividend]
    interest: Interest
    today: Date

    def forward(self, spot, date):
        function = lambda dividend: dividend.amount * self.interest.discount(dividend.date)
        dividends = sum(function(dividend) for dividend in self.dividends if self.today < dividend.date < date)
        discount = self.interest.discount(date)
        if spot <= dividends: raise ArbitrageError()
        return (spot - dividends) / discount



