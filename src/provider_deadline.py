"""Hard deadline around blocking vendor SDK calls; no orphaned worker threads."""
import multiprocessing

from .market_news import NewsFetchError, fetch_ticker_news_result


def _worker(send, fetcher, symbol):
    try:
        send.send((True, fetcher(symbol)))
    except Exception as exc:
        send.send((False, type(exc).__name__))
    finally:
        send.close()


def bounded_fetch(symbol, *, timeout=30.0, fetcher=fetch_ticker_news_result):
    if not 0 < timeout <= 120:
        raise ValueError("provider timeout must be in (0, 120] seconds")
    context = multiprocessing.get_context("spawn")
    receive, send = context.Pipe(duplex=False)
    process = context.Process(target=_worker, args=(send, fetcher, symbol), daemon=True)
    try:
        process.start()
        send.close()
        if not receive.poll(timeout):
            raise TimeoutError("headline provider deadline exceeded")
        try:
            success, result = receive.recv()
        except EOFError:
            raise NewsFetchError("headline provider worker exited") from None
        if not success:
            raise NewsFetchError("headline provider raised " + result)
        return result
    finally:
        receive.close()
        send.close()
        if process.pid is not None:
            if process.is_alive():
                process.terminate()
            process.join(timeout=2)
            if process.is_alive():
                process.kill()
                process.join()
