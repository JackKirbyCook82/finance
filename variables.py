# -*- coding: utf-8 -*-
"""
Created on Weds May 27 2026
@name:   Finance Variables Objects
@author: Jack Kirby Cook
@file:   finance/options.py

"""

import regex as re
import numpy as np
import pandas as pd
from decimal import Decimal
from abc import ABC, abstractmethod

from operator import and_, or_
from numpy.typing import NDArray
from datetime import date as Date
from types import SimpleNamespace
from datetime import datetime as Datetime
from dataclasses import dataclass, asdict, fields
from functools import reduce, cached_property, singledispatchmethod

from finance.enumerations import Enumerations
from support.meta import RegistryMeta

__version__ = "1.0.0"
__author__ = "Jack Kirby Cook"
__all__ = ["Variables", "Metrics", "Collection", "OSI"]
__copyright__ = "Copyright 2026, Jack Kirby Cook"
__license__ = "MIT License"


class VariableError(Exception, metaclass=RegistryMeta): pass
class TickerError(VariableError, register="ticker"): pass
class ExpireError(VariableError, register="expire"): pass
class StrikeError(VariableError, register="strike"): pass
class ForwardMoneyError(VariableError, register="forwardmoney"): pass
class SpotMoneyError(VariableError, register="spotmoney"): pass
class ForwardSigmaError(VariableError, register="forwardsigma"): pass
class SpotSigmaError(VariableError, register="spotsigma"): pass
class TightnessError(VariableError, register="tightness"): pass
class ActivityError(VariableError, register="activity"): pass
class ZScoreError(VariableError, register="zscore"): pass
class MultipleError(VariableError, register="multiple"): pass
class RatioError(VariableError, register="ratio"): pass


class Variable(ABC):
    def __init_subclass__(cls, **kwargs):
        cls.name = kwargs.get("name", getattr(cls, "name", None))

class StrVariable(str, Variable):
    def __str__(self): return self.upper()

class NumVariable(float, Variable):
    def __str__(self): return f"{self:.2f}"

class DateVariable(Date, Variable):
    def __str__(self): return f"{self.strftime('%Y/%m/%d')}"

    def __new__(cls, *args, **kwargs):
        try: attributes = SimpleNamespace(year=args[0].year, month=args[0].month, day=args[0].day)
        except (IndexError, AttributeError):
            try: attributes = SimpleNamespace(year=kwargs["year"], month=kwargs["month"], day=kwargs["day"])
            except KeyError: raise ExpireError()
        return super().__new__(cls, year=attributes.year, month=attributes.month, day=attributes.day)


class TickerVariable(StrVariable, name="ticker"): pass
class ExpireVariable(DateVariable, name="expire"): pass
class StrikeVariable(NumVariable, name="strike"): pass
class ForwardMoneyVariable(NumVariable, name="forwardmoney"): pass
class SpotMoneyVariable(NumVariable, name="spotmoney"): pass
class ForwardSigmaVariable(NumVariable, name="forwardsigma"): pass
class SpotSigmaVariable(NumVariable, name="spotsigma"): pass
class TightnessVariable(NumVariable, name="tightness"): pass
class ActivityVariable(NumVariable, name="activity"): pass
class ZScoreVariable(NumVariable, name="zscore"): pass
class MultipleVariable(NumVariable, name="multiple"): pass
class RatioVariable(NumVariable, name="ratio"): pass


class Variables:
    Ticker = TickerVariable
    Expire = ExpireVariable
    Strike = StrikeVariable
    ForwardMoney = ForwardMoneyVariable
    SpotMoney = SpotMoneyVariable
    ForwardSigma = ForwardSigmaVariable
    SpotSigma = SpotSigmaVariable
    Tightness = TightnessVariable
    Activity = ActivityVariable
    ZScore = ZScoreVariable
    Multiple = MultipleVariable
    Ratio = RatioVariable


class CollectionMeta(RegistryMeta):
    def __init__(cls, *args, **kwargs):
        variable = kwargs.get("variable", getattr(cls, "variable", None))
        super().__init__(*args, register=variable, **kwargs)
        cls.variable = variable

    def __call__(cls, contents):
        name = str(cls.variable.name).lower()
        if isinstance(contents, pd.DataFrame): contents = set(contents[name].unique())
        elif isinstance(contents, pd.Series): contents = set(contents.unique())
        elif isinstance(contents, list): contents = set([getattr(content, name) for content in contents])
        elif isinstance(contents, set):
            if not all([isinstance(content, cls.variable) for content in contents]): raise VariableError[name]()
            else: contents = set(contents)
        else: raise VariableError[name]()
        contents = {cls.variable(content) for content in contents}
        return super().__call__(contents)


class Collection(frozenset, metaclass=CollectionMeta):
    def __init_subclass__(cls, **kwargs): pass

class ListCollection(Collection):
    def __str__(self):
        if not bool(self): return ""
        strings = list(map(str, self))
        return f"{','.join(strings)}"

class RangeCollection(Collection):
    def __str__(self):
        if not bool(self): return ""
        if min(self) == max(self): return str(min(self))
        return f"{str(min(self))}->{str(max(self))}"


class TickerCollection(ListCollection, variable=TickerVariable): pass
class ExpireCollection(RangeCollection, variable=ExpireVariable): pass
class StrikeCollection(RangeCollection, variable=StrikeVariable): pass


class MetricMeta(RegistryMeta):
    def __init__(cls, *args, **kwargs):
        variable = kwargs.get("variable", getattr(cls, "variable", None))
        super().__init__(*args, register=variable, **kwargs)
        cls.variable = variable


class Metric(float, ABC, metaclass=MetricMeta):
    def __init_subclass__(cls, **kwargs): pass
    def __str__(self): return str(self.string)
    def __call__(self, contents):
        variable = str(self.variable.name)
        if isinstance(contents, (pd.DataFrame, pd.Series)):
            series = contents[variable] if isinstance(contents, pd.DataFrame) else contents
            assert series.name == variable



    @property
    @abstractmethod
    def string(self): pass
    @abstractmethod
    def execute(self, dataframe): pass


class DataframeMetric: pass


class ForwardMoneyMetric(Metric, variable=ForwardMoneyVariable):
    @property
    def string(self): return f"|ForwardMoney| <= {float(self):.2f}"
    @singledispatchmethod
    def execute(self, contents): raise TypeError(type(contents))
    @execute.register(pd.Series)
    def execute(self, series): return np.isfinite(series) & (series.abs() <= self)

class SpotMoneyMetric(Metric, variable=SpotMoneyVariable):
    @property
    def string(self): return f"|SpotMoney| <= {float(self):.2f}"
    def execute(self, series): return np.isfinite(series) & (series.abs() <= self)

class ForwardSigmaMetric(Metric, variable=ForwardSigmaVariable):
    @property
    def string(self): return f"|ForwardSigma| <= {float(self):.2f}"
    def execute(self, series): return np.isfinite(series) & (series.abs() <= self)

class SpotSigmaMetric(Metric, variable=SpotSigmaVariable):
    @property
    def string(self): return f"|SpotSigma| <= {float(self):.2f}"
    def execute(self, series): return np.isfinite(series) & (series.abs() <= self)

class TightnessMetric(Metric, variable=TightnessVariable):
    @property
    def string(self): return f"Tightness <= {float(self):.2f}"
    def execute(self, dataframe): return dataframe["tightness"] <= self

class ActivityMetric(Metric, variable=ActivityVariable):
    @property
    def string(self): return f"Activity >= {float(self):.2f}"
    def execute(self, dataframe): return dataframe["activity"] >= self

class MultipleMetric(Metric, variable=MultipleVariable, upward=True):
    @property
    def string(self): return f"Multiple >= {float(self):.2f}"
    def execute(self, dataframe): return dataframe["multiple"] >= self

class RatioMetric(Metric, variable=RatioVariable, upward=True):
    @property
    def string(self): return f"Ratio >= {float(self):.2f}"
    def execute(self, dataframe): return dataframe["ratio"] >= self


@dataclass
class Measure:
    values: NDArray[np.float32]
    metric: Metric

    def __str__(self):
        metric, title, direction, percentage = str(self.metric), str(self.metric.title), str(self.metric.direction), self.percentage
        return f"{title} {direction} {metric} [{self.minimum:+.2f} -> {self.maximum:+.2f}, {percentage.total:.0f}%, {percentage.vaild:.0f}%]"

    @cached_property
    def percentage(self):
        valid = self.population.passing / self.population.valid * 100 if self.population.valid else np.nan
        total = self.population.passing / self.population.total * 100 if self.population.total else np.nan
        return SimpleNamespace(valid=valid, total=total)

    @cached_property
    def population(self):
        if self.metric.upward: passing = self.values >= float(self.metric)
        else: passing = self.values <= float(self.metric)
        passing = np.count_nonzero(passing & np.isfinite(self.values))
        valid = np.isfinite(self.values).sum()
        total = len(self.values)
        return SimpleNamespace(passing=passing, valid=valid, total=total)

    @property
    def maximum(self):
        values = self.values[np.isfinite(self.values)]
        return values.max() if values.size else np.nan

    @property
    def minimum(self):
        values = self.values[np.isfinite(self.values)]
        return values.min() if values.size else np.nan


class MetricsError(Exception): pass
class Metrics(tuple):
    def __init_subclass__(cls, **kwargs):
        variables = kwargs.get("variables", getattr(cls, "variables", None))
        cls.variables = variables

    def __new__(cls, /, **kwargs):
        mapping = dict.fromkeys([str(variable.name).lower() for variable in cls.variables])
        variables = {str(variable.name).lower(): variable for variable in cls.variables}
        for key in list(mapping.keys()):
            try: mapping[key] = kwargs[key]
            except KeyError: raise MetricsError()
        metrics = [Metric[variables[key]](value) for key, value in mapping.items()]
        instance = super().__new__(cls, metrics)
        for metric in metrics:
            attribute = str(metric.variable.name).lower()
            setattr(instance, attribute, metric)
        return instance

    def measures(self, contents):
        for metric in self:
            name = str(metric.variable.name).lower()
            if isinstance(contents, pd.DataFrame): values = contents[name].to_numpy()
            elif isinstance(contents, pd.Series): values = contents.to_numpy()
            elif isinstance(contents, list): values = np.array([getattr(content, name) for content in contents])
            else: raise VariableError[name]()
            if not metric.absolute: pass
            else: values = np.abs(values)
            yield Measure(values, metric)

    def filter(self, dataframe, /, method="and"):
        assert isinstance(method, str) and str(method).lower() in ("and", "or")
        method = str(method).lower()
        mask = [metric(dataframe) for metric in self]
        mask = reduce({"and": and_, "or": or_}[method], mask)
        dataframe = dataframe.where(mask).dropna(how="all", inplace=False)
        return dataframe


class OSIError(Exception): pass
class ParseError(OSIError): pass
class CreateError(OSIError): pass
class EmptyError(OSIError): pass


@dataclass(frozen=True)
class OSI:
    ticker: str; expire: Date; right: Enumerations.Right; strike: float

    def __str__(self):
        ticker = self.ticker.upper()
        expire = self.expire.strftime("%y%m%d")
        right = {right: str(right).upper()[0] for right in Enumerations.Right}[self.right]
        strike = int((Decimal(self.strike) * Decimal("1000")).to_integral_value())
        strike = f"{strike:08d}"
        return f"{ticker}{expire}{right}{strike}"

    def items(self): return asdict(self).items()
    def values(self): return asdict(self).values()
    def keys(self): return asdict(self).keys()

    @classmethod
    def create(cls, contents):
        if isinstance(contents, cls): return contents
        if isinstance(contents, pd.Series): contents = contents.to_dict()
        elif hasattr(contents, "items"): contents = dict(contents.items())
        if isinstance(contents, dict): instance = cls(**{field.name: contents[field.name] for field in fields(cls)})
        elif isinstance(contents, str): instance = cls(*cls.parse(contents))
        elif isinstance(contents, (list, tuple)): instance = cls(*contents)
        else: raise CreateError()
        return instance

    @staticmethod
    def parse(contents):
        pattern = r"^(?P<ticker>[A-Z]+)(?P<expire>\d{6})(?P<right>[PC])(?P<strike>\d{8})$"
        match = re.search(pattern, contents)
        if not match: raise ParseError()
        values = match.groupdict()
        ticker = values["ticker"].upper()
        expire = Datetime.strptime(values["expire"], "%y%m%d").date()
        right = {str(right).upper()[0]: right for right in Enumerations.Right}[values["right"]]
        strike = float(Decimal(values["strike"]) / Decimal("1000"))
        return [ticker, expire, right, strike]


