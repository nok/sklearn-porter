from copy import deepcopy
from json import dumps
from math import inf
from textwrap import indent
from typing import Callable, Tuple, Union

from loguru import logger as L

# scikit-learn
from jinja2 import Environment
from sklearn.ensemble import RandomForestClassifier as RandomForestClassifierClass
from sklearn.tree import DecisionTreeClassifier

# sklearn-porter
from sklearn_porter import enums as enum
from sklearn_porter import exceptions as exception
from sklearn_porter.estimator.EstimatorApiABC import EstimatorApiABC
from sklearn_porter.estimator.EstimatorBase import EstimatorBase


class RandomForestClassifier(EstimatorBase, EstimatorApiABC):
    """Extract model data and port a RandomForestClassifier classifier."""

    SKLEARN_URL = 'sklearn.ensemble.RandomForestClassifier.html'

    DEFAULT_LANGUAGE = enum.Language.JAVA
    DEFAULT_TEMPLATE = enum.Template.COMBINED
    DEFAULT_METHOD = enum.Method.PREDICT

    SUPPORT = {
        enum.Language.C: {
            enum.Template.COMBINED: enum.ALL_METHODS,
        },
        enum.Language.GO: {
            enum.Template.EXPORTED: enum.ALL_METHODS,
        },
        enum.Language.JAVA: {
            enum.Template.COMBINED: enum.ALL_METHODS,
            enum.Template.EXPORTED: enum.ALL_METHODS,
        },
        enum.Language.JS: {
            enum.Template.ATTACHED: enum.ALL_METHODS,
            enum.Template.COMBINED: enum.ALL_METHODS,
            enum.Template.EXPORTED: enum.ALL_METHODS,
        },
        enum.Language.PHP: {
            enum.Template.ATTACHED: enum.ALL_METHODS,
            enum.Template.EXPORTED: enum.ALL_METHODS,
        },
    }

    estimator = None  # type: RandomForestClassifierClass

    def __init__(self, estimator: RandomForestClassifierClass):
        super().__init__(estimator)
        L.info('Create specific estimator `%s`.', self.estimator_name)
        est = self.estimator  # alias

        # Ensure the forest has been fitted and uses supported base estimators:
        if not hasattr(est, 'estimators_') or not est.estimators_:
            raise exception.NotFittedEstimatorError(self.estimator_name)

        first_estimator = est.estimators_[0]
        if not isinstance(first_estimator, DecisionTreeClassifier):
            msg = 'The used base estimator `{}` is not supported yet.'
            msg = msg.format(first_estimator.__class__.__qualname__)
            raise exception.NotSupportedYetError(msg)

        # Cache estimator attributes:
        self.estimators = list(est.estimators_)
        self.n_estimators = len(self.estimators)
        self.n_features = getattr(first_estimator, 'n_features_in_', None)
        if self.n_features is None:
            self.n_features = getattr(first_estimator, 'n_features_', None)
        if self.n_features is None and hasattr(first_estimator, 'tree_'):
            self.n_features = getattr(first_estimator.tree_, 'n_features', None)
        if self.n_features is None:
            raise exception.NotSupportedYetError('Unable to determine number of input features.')
        self.n_classes = est.n_classes_

        # Extract and save meta information:
        self.meta_info = dict(
            n_estimators=self.n_estimators,
            n_classes=self.n_classes,
            n_features=self.n_features,
        )
        L.info('Meta info (keys): {}'.format(self.meta_info.keys()))
        L.opt(lazy=True).debug('Meta info: {}'.format(self.meta_info))

        # Extract and save model data:
        self.model_data = dict(estimators=[])
        for e in self.estimators:
            tree = e.tree_
            missing = getattr(tree, 'missing_go_to_left', None)
            # A split on missing values has a +inf threshold. Represent it as
            # null so the model data can be read by standard JSON decoders.
            thresholds = [None if t == inf else t for t in tree.threshold.tolist()]
            self.model_data['estimators'].append(
                dict(
                    lefts=tree.children_left.tolist(),
                    rights=tree.children_right.tolist(),
                    thresholds=thresholds,
                    classes=tree.value[:, 0, :].tolist(),
                    indices=tree.feature.tolist(),
                    missing_go_to_left=(
                        missing.astype(bool).tolist() if missing is not None
                        else [False] * tree.node_count
                    ),
                )
            )
        L.info('Model data (keys): {}'.format(self.model_data.keys()))
        L.opt(lazy=True).debug('Model data: {}'.format(self.model_data))

    def port(
        self,
        language: enum.Language,
        template: enum.Template,
        class_name: str,
        converter: Callable[[object], str],
        to_json: bool = False,
    ) -> Union[str, Tuple[str, str]]:
        """
        Port an estimator.

        Parameters
        ----------
        language : Language
            The required language.
        template : Template
            The required template.
        class_name : str
            Change the default class name which will be used in the generated
            output. By default the class name of the passed estimator will be
            used, e.g. `DecisionTreeClassifier`.
        converter : Callable
            Change the default converter of all floating numbers from the model
            data. By default a simple string cast `str(value)` will be used.
        to_json : bool (default: False)
            Return the result as JSON string.

        Returns
        -------
        The ported estimator.
        """
        # Placeholders:
        plas = deepcopy(self.placeholders)  # alias
        plas.update(dict(
            class_name=class_name,
            to_json=to_json,
        ))
        plas.update(self.meta_info)
        plas.setdefault('method_name', self.DEFAULT_METHOD.value)

        # Templates:
        tpls = self._load_templates(language.value.KEY)

        # Make 'exported' variant:
        if template == enum.Template.EXPORTED:
            tpl_class = tpls.get_template('exported.class')
            out_class = tpl_class.render(**plas)
            model_data = self.model_data.get('estimators')
            model_data = dumps(model_data, separators=(',', ':'))
            return out_class, model_data

        # Make 'attached' variant:
        if template == enum.Template.ATTACHED:
            tpl_class = tpls.get_template('attached.class')
            tpl_init = tpls.get_template('init')
            model_data = self.model_data.get('estimators')
            model_data = dumps(model_data, separators=(',', ':'))

            if language is enum.Language.PHP:
                model_data = "json_decode('" + model_data + "', true)"

            plas['model'] = tpl_init.render(name='model', value=model_data)
            out_class = tpl_class.render(**plas)
            return out_class

        # Make 'combined' variant:
        # Pick templates:
        tpl_indent = tpls.get_template('indent').render()

        # Generate functions:
        out_fns = []
        for idx, model_data in enumerate(self.model_data.get('estimators')):
            out_fn = self._create_method(
                templates=tpls,
                converter=converter,
                method_index=str(idx),
                class_name=plas.get('class_name'),
                model_data=model_data
            )
            out_fns.append(out_fn)
        out_fns = '\n'.join(out_fns)

        # Generate function names:
        tpl_calls = tpls.get_template('combined.method_calls')
        out_calls = []
        for idx in range(self.meta_info.get('n_estimators')):
            plas_copy = deepcopy(plas)
            plas_copy.update(dict(method_index=idx))
            out_call = tpl_calls.render(**plas_copy)
            out_calls.append(out_call)
        out_calls = '\n'.join(out_calls)

        n_indents = 1
        out_calls = indent(out_calls, n_indents * tpl_indent)
        out_calls = out_calls[(n_indents * len(tpl_indent)):]

        # Make method:
        tpl_method = tpls.get_template('combined.method')
        plas_copy = deepcopy(plas)
        plas_copy.update(dict(methods=out_fns, method_calls=out_calls))
        out_method = tpl_method.render(**plas_copy)

        if language in (enum.Language.JAVA, enum.Language.JS):
            n_indents = 1
            out_method = indent(out_method, n_indents * tpl_indent)
            out_method = out_method[(n_indents * len(tpl_indent)):]

        # Make class:
        tpl_class = tpls.get_template('combined.class')
        copy_plas = deepcopy(plas)
        copy_plas.update(dict(method=out_method))
        out_class = tpl_class.render(**copy_plas)
        return out_class

    def _create_method(
        self,
        templates: Environment,
        converter: Callable[[object], str],
        method_index: str,
        class_name: str,
        model_data: dict,
    ):
        """
        Port a method for a single tree.

        Parameters
        ----------
        templates : Environment
            All relevant templates.
        converter
            The number converter.
        method_index : str
            The index of a single decision tree.
        class_name : str
            The class name.
        model_data : dict
            The model data of the single decision tree.

        Returns
        -------
        out_tree : str
            The created method as string.
        """
        tree = self._create_tree(templates, converter, model_data, 0, 1)

        tpl_tree = templates.get_template('combined.tree')
        out_tree = tpl_tree.render(
            tree=tree,
            n_classes=self.meta_info.get('n_classes'),
            n_estimators=self.meta_info.get('n_estimators'),
            method_index=method_index,
            class_name=class_name
        )
        return out_tree

    def _create_tree(
        self, tpls: Environment, converter: Callable[[object], str],
        model_data: dict, node: int, depth: int
    ):
        """Render a split and its children, or the weights at a leaf."""
        padding = depth * tpls.get_template('indent').render()
        left = model_data['lefts'][node]
        if left == -1:
            return '\n'.join(
                padding + 'classes[{}] = {};'.format(i, converter(weight))
                for i, weight in enumerate(model_data['classes'][node])
                if weight != 0
            )

        threshold = model_data['thresholds'][node]
        split = tpls.get_template('combined.split').render(
            feature='features[{}]'.format(model_data['indices'][node]),
            threshold=None if threshold is None else converter(threshold),
            missing_go_to_left=model_data['missing_go_to_left'][node],
        )
        right = model_data['rights'][node]
        return '\n'.join((
            padding + split,
            self._create_tree(tpls, converter, model_data, left, depth + 1),
            padding + tpls.get_template('else').render(),
            self._create_tree(tpls, converter, model_data, right, depth + 1),
            padding + tpls.get_template('endif').render(),
        ))
