FROM python:3.6-slim
WORKDIR /cade
COPY requirements-cade.txt .
RUN pip install --no-cache-dir --use-deprecated=legacy-resolver -r requirements-cade.txt
COPY . .
RUN python setup.py install
ENV MPLBACKEND=Agg
CMD ["bash"]
