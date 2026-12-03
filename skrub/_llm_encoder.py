import functools
import numbers
import os
import pickle
import threading
import warnings
import weakref
from pathlib import Path

from sklearn.decomposition import PCA
from sklearn.utils.validation import check_is_fitted

from skrub import _dataframe as sbd
from skrub._scaling_factor import scaling_factor
from skrub._to_str import ToStr
from skrub._utils import import_optional_dependency, unique_strings
from skrub.core import SingleColumnTransformer
from skrub.datasets._utils import get_data_dir


class ModelNotFound(ValueError):
    pass


# The sentence-transformers models are shared by all LLMEncoder instances, so
# that a model is loaded only once even when it is used to encode several
# columns (e.g. in a TableVectorizer). They are stored here, keyed by
# (model_name, device). Only the encoders hold strong references to the models,
# so a model is released once no encoder uses it anymore.
_MODELS = weakref.WeakValueDictionary()
_MODELS_LOCK = threading.Lock()


class LLMEncoder(SingleColumnTransformer):
    """Encode string features by applying a pretrained language model \
        downloaded from the HuggingFace Hub.

    This is a thin wrapper around :class:`~sentence_transformers.SentenceTransformer`
    that follows the scikit-learn API, making it usable within a scikit-learn pipeline.

    .. warning::

        To use this class, you need to install the optional ``transformers``
        dependencies for skrub. See the "deep learning dependencies" section
        in the :ref:`installation_instructions` guide for more details.

    Parameters
    ----------
    model_name : str, default="intfloat/e5-small-v2"

        - If a filepath on disk is passed, this class loads the model from that path.
        - Otherwise, it first tries to download a pre-trained
          :class:`~sentence_transformers.SentenceTransformer` model.
          If that fails, tries to construct a model from Huggingface models repository
          with that name.

        The following models have a good performance/memory usage tradeoff:

        - ``intfloat/e5-small-v2``
        - ``all-MiniLM-L6-v2``
        - ``all-mpnet-base-v2``

        You can find more options on the `sentence-transformers documentation
        <https://www.sbert.net/docs/pretrained_models.html#model-overview>`_.

        The default model is a shrunk version of e5-v2, which has shown good
        performance in the benchmark of [1]_.

    n_components : int or None, default=30,
        The number of embedding dimensions. As the number of dimensions is different
        across embedding models, this class uses a :class:`~sklearn.decomposition.PCA`
        to set the number of embedding to ``n_components`` during ``transform``.
        Set ``n_components=None`` to skip the PCA dimension reduction mechanism.

        See [1]_ for more details on the choice of the PCA and default
        ``n_components``.

    device : str, default=None
        Device (e.g. "cpu", "cuda", "mps") that should be used for computation.
        If None, checks if a GPU can be used.
        Note that macOS ARM64 users can enable the GPU on their local machine
        by setting ``device="mps"``.

    batch_size : int, default=32
        The batch size to use during ``transform``.

    token_env_variable : str, default=None
        The name of the environment variable which stores your HuggingFace
        authentication token to download private models.
        Note that we only store the name of the variable but not the token itself.

    cache_folder : str, default=None
        Path to store models. By default ``~/skrub_data``.
        See :func:`skrub.datasets.get_data_dir`.
        Note that when unpickling ``LLMEncoder`` on another machine,
        the ``cache_folder`` path needs to be accessible to store the downloaded model.

    store_weights_in_pickle : bool, default=False
        Whether or not to keep the loaded sentence-transformers model
        in the ``LLMEncoder`` when pickling.

        - When set to False, the ``_estimator`` property is removed from
          the object to pickle, which significantly reduces the size of
          the serialized object. Note that when the serialized object is
          unpickled on another machine, the ``LLMEncoder`` will try to download
          the sentence-transformer model again from HuggingFace Hub.
          This process could fail if, for example, the machine doesn't have
          internet access. Additionally, if you use weights stored on disk
          that are *not* on the HuggingFace Hub (by passing a path to
          ``model_name``), these weights will not be pickled either.
          Therefore you would need to copy them to the machine where you
          unpickle the ``LLMEncoder``.
        - When set to True, the ``_estimator`` property is included in
          the serialized object. Users deploying fine-tuned models stored on
          disk are recommended to use this option. Note that the machine
          where the ``LLMEncoder`` is unpickled must have the same device than
          the machine where it was pickled.

        Note that if a model with the
        same ``model_name`` and ``device`` is already loaded in the process
        where the ``LLMEncoder`` is unpickled, that model is used instead of
        the pickled weights. This means that if a fine-tuned model is unpickled
        under (model_name, device), a new LLMEncoder instance with the same name
        would load the fine-tuned model instead of the pre-trained one, which
        may not be what you want.

    random_state : int, RandomState instance or None, default=None
        Used when the PCA dimension reduction mechanism is used, for reproducible
        results across multiple function calls.

    verbose : int, default=0
        Verbose level, controls whether to show a progress bar or not during
        ``transform``.

        - verbose = 0 does not show a progress bar.
        - verbose >= 1 shows a progress bar.

    Attributes
    ----------
    input_name_ : str
        The name of the fitted column, or "text_enc" if the column has no name.

    pca_ : sklearn.decomposition.PCA
        A fitted PCA to reduce the embedding dimensionality (either PCA or truncation,
        see the ``n_components`` parameter).

    n_components_ : int
        The number of dimensions of the embeddings after dimensionality
        reduction.

    See Also
    --------
    MinHashEncoder :
        Encode string columns as a numeric array with the minhash method.
    GapEncoder :
        Encode string columns by constructing latent topics.
    StringEncoder
        Fast n-gram encoding of string columns.
    SimilarityEncoder :
        Encode string columns as a numeric array with n-gram string similarity.

    Notes
    -----
    This class uses a pre-trained model, so calling ``fit`` or ``fit_transform``
    will not train or fine-tune the model. Instead, the model is loaded from disk,
    and a PCA is fitted to reduce the dimension of the language model's output,
    if ``n_components`` is not None.

    When PCA is disabled, this class is essentially stateless, with loading the
    pre-trained model from disk being the only difference between ``fit_transform``
    and ``transform``.

    The pre-trained model is loaded only once per process and shared by all the
    ``LLMEncoder`` instances that use the same ``model_name`` and ``device``, for
    example when a :class:`~skrub.TableVectorizer` or :class:`~skrub.ApplyToCols`
    encodes several columns. Be aware that parallelizing this class (e.g., using
    :class:`~skrub.TableVectorizer` with ``n_jobs`` > 1) may be computationally
    expensive. This is because with the default joblib backend, each worker is a
    separate process which loads its own copy of the pre-trained model into memory.
    Therefore, we recommend you to let the default n_jobs=None (or set to 1) of the
    TableVectorizer and let pytorch handle parallelism.

    If memory usage is a concern, check the characteristics of your selected model.

    References
    ----------
    .. [1]  L. Grinsztajn, M. Kim, E. Oyallon, G. Varoquaux
            "Vectorizing string entries for data processing on tables: when are larger
            language models better?", 2023.
            https://hal.science/hal-04345931

    Examples
    --------
    >>> import pandas as pd
    >>> from skrub import LLMEncoder

    Let's encode video comments using only 2 embedding dimensions:

    >>> enc = LLMEncoder(
    ...    model_name='intfloat/e5-small-v2', n_components=2
    ... )
    >>> X = pd.Series([
    ...   "The professor snatched a good interview out of the jaws of these questions.",
    ...   "Bookmarking this to watch later.",
    ...   "When you don't know the lyrics of the song except the chorus",
    ... ], name='video comments')

    Fitting does not train the underlying pre-trained deep-learning model,
    but ensure various checks and enable dimension reduction.

    >>> enc.fit_transform(X) # doctest: +SKIP
       video comments_0  video comments_1
    0          0.411395          0.096504
    1         -0.105210         -0.344567
    2         -0.306184          0.248063
    """

    def __init__(
        self,
        model_name="intfloat/e5-small-v2",
        n_components=30,
        device=None,
        batch_size=32,
        token_env_variable=None,
        cache_folder=None,
        store_weights_in_pickle=False,
        random_state=None,
        verbose=0,
        use_caching=False,
    ):
        self.model_name = model_name
        self.n_components = n_components
        self.device = device
        self.batch_size = batch_size
        self.token_env_variable = token_env_variable
        self.cache_folder = cache_folder
        self.store_weights_in_pickle = store_weights_in_pickle
        self.random_state = random_state
        self.verbose = verbose
        self.use_caching = use_caching

    def fit_transform(self, column, y=None):
        """Fit the LLMEncoder from ``column``.

        In practice, it loads the pre-trained model from disk and returns
        the embeddings of the column.

        Parameters
        ----------
        column : pandas or polars Series of shape (n_samples,)
            The string column to compute embeddings from.

        y : None
            Unused. Here for compatibility with scikit-learn.

        Returns
        -------
        X_out : pandas or polars DataFrame of shape (n_samples, n_components)
            The embedding representation of the input.
        """
        del y

        self.to_str = ToStr(convert_category=True)
        column = self.to_str.fit_transform(column)

        self._check_params()

        self.input_name_ = sbd.name(column) or "text_enc"

        if self.use_caching and self.cache_folder is not None:
            X_out = self._vectorize_with_cache(column)
        else:
            X_out = self._vectorize(column)

        if self.n_components is not None:
            if (min_shape := min(X_out.shape)) >= self.n_components:
                self.pca_ = PCA(
                    n_components=self.n_components,
                    copy=False,
                    random_state=self.random_state,
                )
                X_out = self.pca_.fit_transform(X_out)
            else:
                warnings.warn(
                    f"The matrix shape is {(X_out.shape)}, and its minimum is "
                    f"{min_shape}, which is too small to fit a PCA with "
                    f"n_components={self.n_components}. "
                    "The embeddings will be truncated by keeping the first "
                    f"{self.n_components} dimensions instead. "
                    "Set n_components=None to keep all dimensions and remove "
                    "this warning."
                )
                # self.n_components can be greater than the number
                # of dimensions of X_out.
                # Therefore, self.n_components_ below stores the resulting
                # number of dimensions of X_out.
                X_out = X_out[:, : self.n_components]

        # block normalize
        self.scaling_factor_ = scaling_factor(X_out)
        X_out /= self.scaling_factor_

        self.n_components_ = X_out.shape[1]

        cols = self.get_feature_names_out()
        X_out = sbd.make_dataframe_like(column, dict(zip(cols, X_out.T)))
        X_out = sbd.copy_index(column, X_out)

        return X_out

    def transform(self, column):
        """Transform ``column`` using the LLMEncoder.

        This method uses the embedding model loaded in memory during ``fit``
        or ``fit_transform``.

        Parameters
        ----------
        column : pandas or polars Series of shape (n_samples,)
            The string column to compute embeddings from.

        Returns
        -------
        X_out : pandas or polars DataFrame of shape (n_samples, n_components)
            The embedding representation of the input.
        """
        check_is_fitted(self, "_estimator")

        # Error checking at fit time is done by the ToStr transformer,
        # but after ToStr is fitted it does not check the input type anymore,
        # while we want to ensure that the input column is a string or categorical
        # so we need to add the check here.
        if not (sbd.is_string(column) or sbd.is_categorical(column)):
            raise ValueError("Input column does not contain strings.")
        column = self.to_str.transform(column)

        if self.use_caching and self.cache_folder is not None:
            X_out = self._vectorize_with_cache(column)
        else:
            X_out = self._vectorize(column)

        if hasattr(self, "pca_"):
            X_out = self.pca_.transform(X_out)
        elif self.n_components is not None:
            X_out = X_out[:, : self.n_components]

        # block scale
        X_out /= self.scaling_factor_

        cols = self.get_feature_names_out()
        X_out = sbd.make_dataframe_like(column, dict(zip(cols, X_out.T)))
        X_out = sbd.copy_index(column, X_out)

        return X_out

    def _vectorize_with_cache(self, column):
        print(f"vectorizing {column} of type {type(column)}...")
        total_values = sbd.make_dataframe_like(column, {"values": column})
        unique_values = sbd.make_dataframe_like(column, {"values": sbd.unique(column)})
        print("okay for total/unique values")
        outputs_path = os.path.join(
            self.cache_folder,
            self.model_name.replace("/", "-") + "_cached_outputs.pkl",
        )
        temp_path = os.path.join(self.cache_folder, "temp_cache.pkl")

        if os.path.exists(outputs_path):
            print(f"getting cache for {column}")
            with open(outputs_path, "rb") as f:
                cached_values = sbd.make_dataframe_like(column, pickle.load(f))

            if sbd.is_polars(column):
                to_compute = unique_values.join(cached_values, on="values", how="anti")
            else:
                to_compute = unique_values.merge(
                    cached_values, on="values", how="left_anti"
                )
        else:
            cached_values = None
            to_compute = unique_values

        print(f"Computing {to_compute.shape[0]}")

        if not sbd.is_empty_frame(to_compute):
            emb = self._vectorize(to_compute["values"])
            emb_df = sbd.make_dataframe_like(
                to_compute, {str(i): emb[:, i] for i in range(emb.shape[1])}
            )
            new_cache = sbd.with_columns(emb_df, values=to_compute["values"])
            if cached_values is not None:
                new_cache = sbd.concat(cached_values, new_cache)
        else:
            new_cache = cached_values

        with open(temp_path, "wb") as f:
            pickle.dump(new_cache, f)

        os.rename(
            temp_path,
            outputs_path,
        )

        import numpy as np

        if sbd.is_polars(column):
            out_df = total_values.join(
                new_cache, how="left", on="values", coalesce=True
            )
        else:
            out_df = total_values.merge(new_cache, how="left", on="values")

        X_out = sbd.to_numpy(sbd.drop(out_df, "values")).astype(np.float32)

        return X_out

    def _vectorize(self, column):
        is_null = sbd.to_numpy(sbd.is_null(column))
        column = sbd.to_numpy(column)
        unique_x, indices_x = unique_strings(column, is_null)

        # sentence-transformers deals with converting a torch tensor
        # to a numpy array, on CPU.

        return self._estimator.encode(
            unique_x,
            normalize_embeddings=False,
            batch_size=self.batch_size,
            show_progress_bar=bool(self.verbose),
        )[indices_x]

    @functools.cached_property
    def _estimator(self):
        return self._share_estimator()

    def _share_estimator(self, estimator=None):
        """Get the model from the models shared by all instances.

        The model is loaded if it is not shared yet. If ``estimator`` is passed
        (e.g. when unpickling an encoder that stored its weights), it is shared
        instead of loading the model, unless the model is already shared.
        """
        key = (str(self.model_name), self.device)
        # The lock avoids loading the same model several times when encoders are
        # fitted concurrently in different threads.
        # Note that if a thread forks while another thread is holding the lock,
        # then this would cause a deadlock. For simplicity, we ignore this case.
        with _MODELS_LOCK:
            shared = _MODELS.get(key)
            if shared is None:
                shared = self._load_estimator() if estimator is None else estimator
                _MODELS[key] = shared
        return shared

    def _load_estimator(self):
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r".*IProgress not found.*",
            )
            st = import_optional_dependency(
                "sentence_transformers",
                extra=(
                    "The LLMEncoder requires sentence-transformers and its"
                    " dependencies. Please see"
                    " https://skrub-data.org/stable/install.html#deep-learning-dependencies"
                    " for the installation guide."
                ),
            )

        self._cache_folder = get_data_dir(
            name=self.model_name, data_home=self.cache_folder
        )

        if self.token_env_variable is not None:
            token = os.getenv(self.token_env_variable)
        else:
            token = None

        try:
            estimator = st.SentenceTransformer(
                self.model_name,
                device=self.device,
                cache_folder=self._cache_folder,
                token=token,
            )
        except OSError as e:
            raise ModelNotFound(
                f"{self.model_name} is not a local folder and is not a valid "
                "model identifier listed on 'https://huggingface.co/models'.\n "
                "If this is a private repository, make sure to pass a token having "
                "permission to this repo by setting this token as an environment "
                "variable, and passing this variable to the LLMEncoder as "
                "`token_env_variable=<your_token_env_variable>`"
            ) from e
        return estimator

    def _check_params(self):
        # XXX: Use sklearn _parameter_constraints instead?
        if self.n_components is not None and not isinstance(
            self.n_components, numbers.Integral
        ):
            raise ValueError(
                f"Got n_components={self.n_components!r} but expected an integer "
                "or None."
            )

        if not (isinstance(self.batch_size, numbers.Integral) and self.batch_size > 0):
            raise ValueError(
                f"Got batch_size={self.batch_size} but expected a positive integer"
            )

        if not (isinstance(self.verbose, numbers.Integral) and self.verbose >= 0):
            raise ValueError(
                f"Got verbose={self.verbose!r} but expected a non-negative integer"
            )

        if self.cache_folder is not None and not isinstance(
            self.cache_folder, (str, bytes, Path)
        ):
            raise ValueError(
                f"Got cache_folder={self.cache_folder} but expected a "
                "str, bytes or Path type."
            )

        if not isinstance(self.model_name, (str, Path)):
            raise ValueError(
                f"Got model_name={self.model_name} but expected a str or a Path type."
            )
        return

    def __getstate__(self):
        state = self.__dict__.copy()
        # Always dump self._cache_folder because it is overwritten when the model
        # is loaded, and it shows an absolute path on the user machine.
        # However, we have to include self.cache_folder in the serialized object
        # because that is a parameter provided by the user.
        remove_props = ["_cache_folder"]
        if not self.store_weights_in_pickle:
            remove_props.append("_estimator")

        for prop in remove_props:
            if prop in state:
                del state[prop]

        return state

    def __setstate__(self, state):
        state = state.copy()
        estimator = state.pop("_estimator", None)
        super().__setstate__(state)
        if estimator is not None:
            self._estimator = self._share_estimator(estimator)

    def get_feature_names_out(self, input_features=None):
        """Return a list of features generated by the transformer.

        Each feature has format ``{input_name}_{n_component}`` where ``input_name``
        is the name of the input column, or a default name for the encoder, and
        ``n_component`` is the idx of the specific feature.

        Parameters
        ----------
        input_features : None
            The input features. Ignored, only here for compatibility.

        Returns
        -------
        list of str
            The list of feature names.
        """
        check_is_fitted(self, "n_components_")
        num_digits = len(str(self.n_components_ - 1))
        return [
            f"{self.input_name_}_{str(i).zfill(num_digits)}"
            for i in range(self.n_components_)
        ]

    def flush_cache(self):
        if self.use_caching:
            cache_file = os.path.join(
                self.cache_folder,
                self.model_name.replace("/", "-") + "_cached_outputs.pkl",
            )
            if os.path.exists(cache_file):
                os.remove(cache_file)
        else:
            warnings.warn("This LLMEncoder is not set to use caching.")
