.. _devguide_docker:

======================
Deployment with Docker
======================

OpenMC can be easily deployed using `Docker <https://www.docker.com/>`_ on any
Windows, Mac or Linux system. With Docker running, execute the following
command in the shell to build a `Docker image`_ called ``debian/openmc:latest``:

.. code-block:: sh

    docker build -t debian/openmc:latest https://github.com/openmc-dev/openmc.git#develop

.. note:: This may take 5 -- 10 minutes to run to completion.

After building the Docker image, you can run the following to see the names of
all images on your machine, including ``debian/openmc:latest``:

.. code-block:: sh

    docker image ls

Now you can run the following to create a `Docker container`_ called
``my_openmc`` based on the ``debian/openmc:latest`` image:

.. code-block:: sh

    docker run -it --name=my_openmc debian/openmc:latest

This command will open an interactive shell running from within the
Docker container where you have access to use OpenMC.

.. note:: The ``docker run`` command supports many options_
          for spawning containers -- including `mounting volumes`_ from the
          host filesystem -- which many users will find useful.

.. _Docker image: https://docs.docker.com/get-started/docker-concepts/the-basics/what-is-an-image/
.. _Docker container: https://www.docker.com/resources/what-container
.. _options: https://docs.docker.com/reference/cli/docker/container/run/
.. _mounting volumes: https://docs.docker.com/engine/storage/volumes/
