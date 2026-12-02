.. _contributing:

Contributing guide
==================

First off, thank you for taking the time to contribute!

Below are some guidelines to help you get started.


Have a question?
----------------

If you have any questions, feel free to reach out:

- Join our community on `Discord <https://discord.gg/ABaPnm7fDC>`_ for general chat and Q&A.
- Alternatively, you can `start a discussion on GitHub <https://github.com/skrub-data/skrub/discussions>`_.

Policy about AI usage in contributions
--------------------------------------

AI agents made writing code and finding bugs cheaper and faster.
However, reviewing and triaging issues to allocate maintainers time is still a
very time consuming process. As we want to ensure high code quality and maximize
maintainability, PRs and issues are reviewed by a **human** maintainer.

To avoid overwhelming the maintainers, we enforce the following policy on AI usage:

- It is completely fine to use AI agents to generate code for an issue, but the
contributor should still read, understand and be able to defend the choices made
by their agent.
- Opening an issue claiming that a fix is available does not mean that the issue will be
assigned to the author, nor that the issue will be taken up in the short term.
- skrub maintainers reserve full discretion over which issues can be taken up, and
decide the priority of issues. If an issue is deemed to be "low priority", it may
not sit without feedback from the maintainers for a long time.
- PRs that are opened without prior agreement with the contributors will be closed.

The intent of enforcing these rules is to lower the burden on the maintainers
and ensure that skrub maintains a high level of code quality.

How can I contribute?
---------------------

Reporting bugs
~~~~~~~~~~~~~~

Using the library is the best way to discover bugs and limitations. If you find one,
please:

1. **Check if an issue already exists**
   by searching the `GitHub issues <https://github.com/skrub-data/skrub/issues?q=is%3Aissue>`_

   - If **open**, leave a 👍 on the original message to signal that you are also affected.
   - If closed, check for one of the following:
      - A **merged pull request** may indicate the bug is fixed. Update your
        skrub version or note if the fix is pending a release.
      - A **wontfix** label or reasoning may be provided if the issue was
        closed without a fix.
2. If the issue does not exist, `create a new one <https://github.com/skrub-data/skrub/issues/new>`_.

How to submit a bug report?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

To help us assess the priority the issue quickly, please include:

- A **clear and descriptive title**.
- A **summary of the expected result**.
- Any **additional details** where the bug might occur or doesn't occur unexpectedly, including if possible
**how did you encounter the bug while using skrub**.
- A **code snippet** that reproduces the issue, if applicable.
- **Version information** for Python, skrub, and relevant dependencies (e.g., scikit-learn, numpy, pandas).

We prioritize issues that are accompanied by actual skrub use cases over issues
without a practical example: it is more important to us to provide value to users
rather than hunting every last bug in the library.

How to write an example in the gallery?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
We highly encourage contributors to add examples to the documentation
when they add new features, or if they have a use case that is not yet covered
in the documentation.

You can find a guide on how to write examples in the :ref:`example guide <tutorial_write_example>`.


Suggesting enhancements
~~~~~~~~~~~~~~~~~~~~~~~

If you have an idea for improving skrub, whether it's a fix
or a new feature, first:

- **Check if it has been proposed or implemented** by reviewing
  `open pull requests <https://github.com/skrub-data/skrub/pulls?q=is%3Apr>`_.
- If not, `submit a new issue <https://github.com/skrub-data/skrub/issues/new>`_
  with your proposal before writing any code.

How to submit an enhancement proposal?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

When proposing an enhancement:

- **Use a clear and descriptive title**.
- **Explain the goal** of the enhancement.
- Provide a **detailed step-by-step description** of the proposed change.
- **Link to any relevant resources** that may support the enhancement.


If the enhancement proposal is validated
''''''''''''''''''''''''''''''''''''''''

Once your enhancement proposal is approved, let the maintainers know the following:

- **If you will write the code and submit a Pull Request (PR)**:
  Contributing the feature yourself is the quickest way to see it implemented.
  We're here to guide you through the process if needed! To get started,
  refer to the section :ref:`writing-your-first-pull-request`.
- **If you won't be writing the code**:
  A developer can then take over the implementation.
  However, please note that we cannot guarantee how long
  it will take for the feature to be added.


If the enhancement is refused
'''''''''''''''''''''''''''''

Although many ideas are great, not all will align with the objectives
of skrub.

If your enhancement is not accepted, consider implementing it
as a separate package that builds on top of skrub!

We would love to see your work, and in some cases, we might even
feature your package in the official repository.


.. _writing-your-first-pull-request:

Writing your first Pull Request
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Preparing the ground
^^^^^^^^^^^^^^^^^^^^


Before writing any code, make sure you have discussed your plans with the maintainers.
You can do this by opening a new issue to discuss a specific improvement (as
described above), or by commenting on an existing issue to express your interest in working on it.

Be sure to **get approval from the maintainers** before you start coding, and especially
before opening any new pull requests (PRs). This helps prevent issues such as multiple
people working on the same problem independently, or working on an issue that is
not clearly defined. Without prior discussion, **your PR may be closed** for being out
of scope or unrelated to the problem at hand.

Every PR should link to the issue it addresses by writing ``Fixes #ISSUE_NUMBER``
in the body of the PR.

Setting up the environment
^^^^^^^^^^^^^^^^^^^^^^^^^^
.. _fork-project:

Fork the project
'''''''''''''''''

To contribute to the project, you first need to
`fork skrub on GitHub <https://github.com/skrub-data/skrub/fork>`_.

That will enable you to push your commits to a branch *on your fork*.


Clone your fork
''''''''''''''''

Clone your forked repo to your local machine:

.. code:: console

    git clone https://github.com/<YOUR_USERNAME>/skrub
    cd skrub

Next, add the *upstream* remote (i.e. the official skrub repository). This allows you
to pull the latest changes from the main repository:

.. code:: console

    git remote add upstream https://github.com/skrub-data/skrub.git

Verify that both the origin (your fork) and upstream (official repo)
are correctly set up:

.. code:: console

    git remote -v

You should see something like this:

.. code:: console

    origin  git@github.com:<YOUR_USERNAME>/skrub.git (fetch)
    origin  git@github.com:<YOUR_USERNAME>/skrub.git (push)
    upstream        git@github.com:skrub-data/skrub.git (fetch)
    upstream        git@github.com:skrub-data/skrub.git (push)


Set up your environment
''''''''''''''''''''''

Set up the development environment.
You can set up a virtual environment with Conda, or with python's ``venv``:

- With `conda <https://docs.conda.io/projects/conda/en/latest/user-guide/tasks/manage-environments.html>`__:

.. code:: console

    conda create -n env_skrub python=3.13
    conda activate env_skrub

- With `venv <https://docs.python.org/3/library/venv.html>`__:

.. code:: console

    python -m venv env_skrub
    source env_skrub/bin/activate

Install the local package at the root of your local copy of skrub in editable mode. Modifications done in the source folder are reflected in the installed package.

.. code:: console

    pip install -e .

For installing with development dependencies:

.. code:: console

    pip install -e ".[dev]"


Installing pre-commit hooks
'''''''''''''''''''''''''''
Enabling pre-commit hooks ensures code style consistency by triggering checks (mainly formatting) every time you run a ``git commit``.

.. code:: console

    pre-commit install


Optionally, configure Git to ignore certain revisions in git blame and
IDE integrations. These revisions are listed in .git-blame-ignore-revs:

.. code:: console

    git config blame.ignoreRevsFile .git-blame-ignore-revs


Run the tests
''''''''''''''

To ensure your environment is correctly set up, run the test suite:

.. code:: console

    pytest --pyargs skrub

Testing should take about 5 minutes.


Now that the development environment is ready, you may create a new branch and start working on the new issue.

.. code:: sh

   # fetch latest updates and start from the current head
   git fetch upstream
   git checkout -b my-branch-name-eg-fix-issue-123
   # make some changes
   git add ./the/file-i-changed
   git commit -m "my message"
   git push --set-upstream origin my-branch-name-eg-fix-issue-123



At this point, if you visit again the `pull requests
page <https://github.com/skrub-data/skrub/pulls>`__ github should show a
banner asking if you want to open a pull request from your new branch.


.. _implementation guidelines:

Implementation Guidelines
^^^^^^^^^^^^^^^^^^^^^^^^^

When contributing, keep these project goals in mind:

- **Pure Python code**: Avoid using binary extensions, Cython, or other compiled languages.
- **Production-friendly code**:
    - Target the widest possible range of Python versions and dependencies.
    - Minimize the use of external dependencies.
    - Ensure backward compatibility as much as possible.
- **Performance over readability**:
  Optimized code may be less readable, so please include clear and detailed comments.
  Refer to this `best practice guide <https://stackoverflow.blog/2021/12/23/best-practices-for-writing-code-comments/>`_.
- **Explicit variable/function names**: Use descriptive, verbose names for clarity.
- **Document public API components**:
    - Document all public functions, methods, variables, and class signatures.
    - The public API refers to all components available for import and use by library users. Anything that doesn't begin with an underscore is considered part of the public API.

Checking the quality of your code contribution
----------------------------------------------

Testing the code
~~~~~~~~~~~~~~~~

Tests for files in a given folder should be located in a sub-folder
named ``tests``: tests for skrub objects are located in ``skrub/tests/``,
tests for the dataframe API are in ``skrub/_dataframe/tests/`` and so on.

Tests should check all functionalities of the code that you are going to
add. If needed, additional tests should be added to verify that other
objects behave correctly.

Consider an example: your contribution is for the
``AmazingTransformer``, whose code is in
``skrub/_amazing_transformer.py``. The ``AmazingTransformer`` is added
as one of the default transformers for ``TableVectorizer``.

As such, you should add a new file testing the functionality of
``AmazingTransformer`` in ``skrub/tests/test_amazing_transformer.py``,
and update the file ``skrub/tests/test_table_vectorizer.py`` so that it
takes into account the new transformer.

Additionally, you might have updated the internal dataframe API in
``skrub/_dataframe/_common.py`` with a new function,
``amazing_function``. In this case, you should also update
``skrub/_dataframe/tests/test_common.py`` to add a test for the
``amazing_function``.

Run each updated test file using ``pytest``
(`pytest docs <https://docs.pytest.org/en/stable>`_):

.. code:: sh

   pytest -vsl skrub/tests/test_amazing_transformer.py \
   skrub/_dataframe/tests/test_common.py \
   skrub/_dataframe/tests/test_table_vectorizer.py

The ``-vsl`` flag provides more information when running the tests.

It is also possible to run a specific test, or set of tests using the
commands ``pytest the_file.py::the_test``, or
``pytest the_file.py -k 'test_name_pattern'``. This is helpful to avoid
having to run all the tests.

If you work on Windows, you might have some issues with the working
directory if you use ``pytest``, while ``python -m pytest ...`` should
be more robust.

Once you are satisfied with your changes, you can run all the tests to make sure
that your change did not break code elsewhere:

.. code:: sh

    pytest -s skrub/tests

Finally, sync your changes with the remote repository and wait for CI to run.

Checking coverage on the local machine
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Checking coverage is one of the operations that is performed after
submitting the code. As this operation may take a long time online, it
is possible to check whether the code coverage is high enough on your
local machine.

Run your tests with the ``--cov`` and ``--cov-report`` arguments:

.. code:: sh

   pytest -vsl skrub/tests/test_amazing_transformer.py --cov=skrub --cov-report=html

This will create the folder ``htmlcov``: by opening
``htmlcov/index.html`` it is possible to check what lines are covered in
each file.

Updating doctests
~~~~~~~~~~~~~~~~~

If you alter the default behavior of an object, then this might affect
the docstrings. Check for possible problems by running

.. code:: sh

   pytest skrub/path/to/file


Formatting and pre-commit checks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Formatting the code well helps with code development and maintenance,
which why is skrub requires that all commits follow a specific set of
formatting rules to ensure code quality.

Luckily, these checks are performed automatically by the ``pre-commit``
tool (`pre-commit docs <https://pre-commit.com>`__) before any commit
can be pushed. Something worth noting is that if the ``pre-commit``
hooks format some files, the commit will be canceled: you will have to
stage the changes made by ``pre-commit`` and commit again.

Ensuring the documentation builds
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

..
  Inspired by: https://github.com/scikit-learn/scikit-learn/blob/main/doc/developers/contributing.rst

First, make sure you have properly installed the development version of skrub.
You can follow the :ref:`installation_instructions` > "From source" section, if needed.

To build the documentation, you need to be in the ``doc`` folder:

.. code:: bash

    cd doc

To generate the full documentation, including the example gallery,
run the following command:

.. code:: bash

    make html

On Windows, use:

.. code:: bat

    make.bat html

.. note::

   If you are working on Windows, building the example ``1131_optuna_choices``
   may fail with a permission error when running ``make.bat html``. This is
   because optuna uses symlinks for file locking, which requires admin
   privileges on Windows by default. The rest of the documentation build
   should run without problem, so it is safe to ignore this error if your
   contribution does not touch that particular example.

The documentation will be generated in the ``_build/html/`` directory
and are viewable in a web browser, for instance by opening the local
``_build/html/index.html`` file.

Running all the examples can take a while, so if you only want to generate
specific examples, you can use the following command with a regex pattern:

.. code:: bash

    make html EXAMPLES_PATTERN=your_regex_goes_here

On Windows, use:

.. code:: bat

    make.bat html EXAMPLES_PATTERN=your_regex_goes_here

This is especially helpful when you're only modifying or checking a few examples.

It is also possible to build the documentation without running the examples
without running the examples by using the following command:

.. code:: bash

    make html-noplot

On Windows, use:

.. code:: bat

    make.bat html-noplot

This command generates the documentation without re-executing the examples, which can
take a long time. This is useful if you are only modifying the documentation itself, such as fixing
typos or improving explanations.


**Using pixi**

You can download and install pixi from `here <https://pixi.sh/latest/>`_.

From the repository root:

.. code:: bash

    # Build documentation without running examples (faster)
    pixi run build-doc-quick

    # Build the full documentation, including examples
    pixi run build-doc

    # Clean previously built documentation
    pixi run clean-doc

The documentation will be generated in the ``doc/_build/html/`` directory.
You can view it by opening the local ``doc/_build/html/index.html`` file.

.. warning::

   On Intel-based macOS systems (``osx-64``), some pixi environments may not
   resolve correctly due to missing upstream package builds (e.g., for PyTorch).
   If you encounter issues, you can always fall back to using ``make`` as
   described above.

Editing the API reference documentation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**All public functions and classes must be documented in the API
reference**, hence when adding a public function or class, a new entry must be
added, as detailed just above.

To add a new entry to the :ref:`API reference documentation<api_ref>` or change its
content, head to ``doc/api_reference.py``. This data is then used by ``doc/conf.py``
to render templates located at ``doc/reference/*.rst.template``.


Submitting your code
--------------------

Once you have pushed your commits to your remote repository, you can submit
a PR by clicking the "Compare & pull request" button on GitHub,
targeting the skrub repository.

Updating the changelog
~~~~~~~~~~~~~~~~~~~~~~
Any user-facing change to the codebase needs to be reported in the changelog,
found in the ``CHANGES.rst`` file in the root of the repository. A user-facing
change is any change to a functionality of skrub that users are expected to interact
with: for example, adding or removing a parameter, adding a new transformer,
deprecating a function, etc.

Changes made in the test suite, or changes made in the
private parts of the library, should not be reported, unless they bring some benefit
to the user (such as performance improvements). Normally, changes made to the
documentation, such as typo or formatting fixes, are not reported either, while
new examples usually can be added.
Depending on the nature of the PR, a maintainer may add the "no
changelog needed" label to skip the corresponding check if a changelog entry isn't
relevant.

Changelog entries need to follow a specific format: the change should be described
in sufficient detail for users to understand how they may be affected, and the
entry must list both the PR number and the GitHub username of the author(s) of the
PR.

Here is an example:

.. code:: bash

   - :meth:`DataOp.skb.apply` now allows passing extra named arguments to the
  estimator's methods through the parameters ``fit_kwargs``, ``predict_kwargs``
  etc. :pr:`1642` by :user:`Jérôme Dockès <jeromedockes>`.

The PR number is reported with the directive ``:pr:`NUMBER```, and the author
of the PR uses the directive ``:user:`AUTHOR NAME <GITHUB HANDLE>```.

Missing changelog entries, or changelog entries that do not follow the format,
will fail the changelog check in the CI.

Continuous Integration (CI)
~~~~~~~~~~~~~~~~~~~~~~~~~~~
After creating your PR, CI tools will run proceed to run all the tests on all
configurations supported by skrub.

- **Github Actions**:
  Used for testing skrub across various platforms (Linux, macOS, Windows)
  and dependencies.
- **CircleCI**:
  Builds and verifies the project documentation.

If any of the following markers appears in the commit message, the following
actions are taken.

    ====================== ===================
    Commit Message Marker  Action Taken by CI
    ---------------------- -------------------
    [ci skip]              CI is skipped completely
    [skip ci]              CI is skipped completely
    [skip github]          CI is skipped completely
    [deps nightly]         CI is run with the nightly builds of dependencies
    [doc skip]             Docs are not built
    [doc quick]            Docs built, but excludes example gallery plots
    [doc build]            Docs built including example gallery plots (longer)
    ====================== ===================

Note that by default the documentation is built, but only the examples that are
directly modified by the pull request are executed.

CI is testing all possible configurations supported by skrub, so tests may fail
with configurations different from what you are developing with. If this is the
case,  it is possible to run the tests in the environment that is failing by
using `pixi <https://pixi.sh/latest/>`_. For example if the env is ``ci-py309-min-optional-deps``, it is
possible to replicate it using the following command:

.. code:: sh

   pixi run -e ci-py309-min-optional-deps  pytest skrub/tests/path/to/test

This command downloads the specific environment on the machine, so you can test
it locally and apply fixes, or have a clearer idea of where the code is failing
to discuss with the maintainers.

Finally, if the remote repository was changed, you might need to run
  ``pre-commit run --all-files`` to make sure that the formatting is
  correct.

Integration
^^^^^^^^^^^

Community consensus is key in the integration process. Expect a minimum of
1 to 3 reviews from maintainers depending on the size of the change before we consider
merging the PR.
