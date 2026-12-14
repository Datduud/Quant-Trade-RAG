import re
import numpy as np
from sentence_transformers import SentenceTransformer


# Load the same embedding model used by your RAG application
embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)


def split_sentences(text):
    """Split extracted text into sentences."""
    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        return []

    # Simple sentence splitter for a first prototype.
    # Abbreviations and decimal numbers may need special handling.
    return [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", text)
        if sentence.strip()
    ]


def semantic_chunk(
    text,
    max_words=180,
    min_words=30,
    similarity_threshold=0.9
):
    sentences = split_sentences(text)

    if not sentences:
        return []

    # Normalize vectors so their dot product gives cosine similarity.
    embeddings = embedding_model.encode(
        sentences,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    chunks = []
    current_sentences = [sentences[0]]
    current_words = len(sentences[0].split())

    for i in range(1, len(sentences)):
        sentence = sentences[i]
        sentence_words = len(sentence.split())

        # Similarity between consecutive sentences
        similarity = float(
            np.dot(embeddings[i - 1], embeddings[i])
        )

        semantic_break = (
            similarity < similarity_threshold
            and current_words >= min_words
        )

        size_break = (
            current_words + sentence_words > max_words
        )

        if semantic_break or size_break:
            chunks.append(" ".join(current_sentences))

            current_sentences = [sentence]
            current_words = sentence_words
        else:
            current_sentences.append(sentence)
            current_words += sentence_words

    # Don't forget the final chunk
    if current_sentences:
        chunks.append(" ".join(current_sentences))

    return chunks


if __name__ == "__main__":
    sample_text = """
    Credit risk is the possibility that a borrower will fail to meet
    their contractual obligations. Lenders assess this risk before
    approving a loan, using information about the borrower's income,
    existing debt, and repayment history. A credit score summarizes
    some of these characteristics into a numerical indicator of
    creditworthiness. Higher scores generally indicate lower expected
    default risk, although the relationship varies across populations.

    Probability of default estimates the likelihood that a borrower
    will default over a specified time horizon. Banks often estimate
    this probability using historical repayment records and borrower
    characteristics. Logistic regression is one method for estimating
    default probabilities because it produces outputs between zero
    and one. The resulting estimates can be calibrated against observed
    default rates to improve their reliability.

    Expected credit loss combines probability of default, loss given
    default, and exposure at default. Loss given default represents
    the proportion of an exposure that the lender expects to lose
    after accounting for recoveries. Exposure at default estimates
    the amount owed when default occurs. These components allow a bank
    to estimate potential losses across a portfolio of loans.

    A bank's capital adequacy ratio measures its capital relative to
    risk-weighted assets. Regulators use this ratio to assess whether
    a bank has sufficient capital to absorb unexpected losses. Credit
    risk contributes to risk-weighted assets, but operational risk
    and market risk can also affect the calculation. A bank with a
    higher ratio may have a larger buffer against losses, although
    the ratio alone does not establish that the bank is financially
    healthy.

    Market risk arises when changes in market prices or interest rates
    cause the value of a financial position to change. Value at Risk
    estimates a loss threshold over a specified horizon and confidence
    level. For example, a one-day VaR at the 99 percent confidence
    level estimates a loss threshold that should be exceeded on about
    one percent of days under the model's assumptions. VaR does not
    describe how severe losses could become beyond that threshold.

    Historical simulation estimates VaR by applying historical market
    changes to a current portfolio. The method does not require returns
    to follow a particular parametric distribution, but its results
    depend heavily on the historical observation window. A period
    containing unusually calm markets may underestimate risk during
    a subsequent crisis. Volatility can also change over time, making
    older observations less representative of current conditions.

    Expected shortfall measures the average loss in the tail beyond
    a specified VaR threshold. Unlike VaR, it attempts to describe the
    severity of losses once the threshold has been exceeded. This makes
    expected shortfall useful when comparing portfolios with different
    tail-risk characteristics. However, its estimates can be unstable
    when extreme-loss observations are scarce.

    Diversification reduces concentration by distributing investments
    across assets whose returns do not move perfectly together.
    Holding many securities does not necessarily provide effective
    diversification if those securities are exposed to the same economic
    factors. Correlation estimates help investors understand how assets
    have moved together historically, but correlations can increase
    during periods of market stress.

    Portfolio volatility measures the variability of portfolio returns.
    For a portfolio containing multiple assets, volatility depends on
    individual asset variances and the covariances between asset pairs.
    Consequently, adding a volatile asset can sometimes reduce total
    portfolio volatility if its returns have sufficiently low covariance
    with the existing holdings. The effect cannot be determined from
    the new asset's volatility alone.

    Credit risk models can also be evaluated using discrimination
    metrics. The area under the receiver operating characteristic curve
    measures how well a model ranks defaulted borrowers above
    non-defaulted borrowers. A high area under the curve indicates
    strong ranking performance, but it does not guarantee that the
    predicted probabilities are well calibrated. Calibration and
    discrimination therefore measure different aspects of model quality.

    Model calibration compares predicted probabilities with observed
    event frequencies. If borrowers assigned a ten percent probability
    of default experience defaults at a rate close to ten percent over
    a suitable evaluation sample, those predictions are well calibrated
    for that group. A model can rank borrowers effectively while
    systematically overestimating their absolute default probabilities.

    Finally, a model's performance may deteriorate when economic
    conditions change. Population stability index is one measure used
    to identify changes in the distribution of model inputs or scores.
    A large shift can signal that the development population no longer
    resembles the current population. However, population stability
    index alone cannot establish that predictive accuracy has declined,
    so it should be considered alongside outcome-based validation.
    """

    for threshold in [0.34, 0.35]:
        chunks = semantic_chunk(
            sample_text,
            max_words=256,
            min_words=10,
            similarity_threshold=threshold
        )

        print(f"\nThreshold: {threshold}")
        print(f"Number of chunks: {len(chunks)}")

        for i, chunk in enumerate(chunks):
            print(f"\nChunk {i}:")
            print(chunk)
