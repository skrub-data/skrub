===============================
Vision: Where is skrub heading?
===============================

.. currentmodule:: skrub

Vision Statement
================

Skrub is a Python package that makes it easier to do machine learning with dataframes.

The development of skrub has three main objectives:

- Provide robust and powerful tools for data cleaning and feature engineering
  (such as the :class:`TableVectorizer`, and ensure these tools are compatible
  with scikit-learn.
- Enable a data leakage-resistant workflow through the construction of stateful
  pipelines that can accept arbitrary code via the :ref:`DataOps framework <user_guide_data_ops_index>`
- Do so in a collaborative fashion through open source development.

|

Skrub is also built on rigorous academic work, which drives the choice of algorithms,
methods and default parameters. We keep the benchmarks used to choose the defaults
in a separate `repository <https://github.com/skrub-data/skrub-benchmarks>`__.
For more information about some of the papers that skrub is based on, check
:ref:`_about`.

Roadmap
=======

In an open-source project, roadmaps can be whishful thinking: things
happen in an iterative way, often guided by the community.

We however decided to communicate on what we would like to do in the next
6 months to give a better idea of the vision.

From shorter term to longer term:

- Better support for time series

- Automatic feature synthesis in databases, building on the assembling
  features

- Join discovery to work in data lakes where the tables are not in a
  clean relational database

- Data namespaces, lazy data loading, out of core computing using
  database engines (e.g., duckdb)

Imputation is out of skrub's scope: scikit-learn implements transformers
that perform imputation. Academic work has also shown that imputation is
expensive and often does not improve prediction results
(https://arxiv.org/pdf/2407.19804).
