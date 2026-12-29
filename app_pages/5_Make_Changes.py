import streamlit as st
import dbtools
import utils

utils.title(
"Make Changes", 
"manufacturing",
"Change attendance records and student details."
)
options = [
"**Change Log**",
"**Modify Name**",
"**Modify Register**",
"**Register Student**",
"**Remove Student**",
"**Modify Model**"
]

if "key" not in st.session_state:
    st.session_state["key"] = False  

if st.session_state["key"] == False:
    utils.password()

elif st.button("Close modification page", icon=":material/lock:"):
    st.session_state["key"] = False

else:
    tabs = st.tabs(options)
    with tabs[0]: 
        dbtools.changeLog()
    with tabs[1]: 
        dbtools.ModifyName()
    with tabs[2]:
        dbtools.ModifyRegister()
    with tabs[3]: 
        dbtools.RegisterStudent()
    with tabs[4]: 
        dbtools.RemoveStudent()
    with tabs[5]:
        utils.subheader(
            "Face Recognition Model",
            icon="robot",
            desc="This page allows admins to easily make new models for new sessions."
        )

        st.markdown("""
        :red[**Make a new model**]\n
        :gray[The created model does not inherit any knowlegde from the old model. 
        The data from the training dataset is used to train this model, all models use the
        same architecture, hence they behave the same. Despite this, accuracy can vary depending
        on the quality of the provided dataset.]

        :red[**Update old model**]\n
        :gray[Updating an old model is useful because when students ascend to a higher class,
        the model from their previous class can be used. The model already knows the students
        accurately, so it is better to keep using the model rather than making a new one. 
        This also eliminates the need to record new videos for the dataset.]

        :gray[Still, for new students, videos can be recorded. Updating the model allows it to gain
        knowledge of the new students while keeping knowledge of the older ones.]
        """)

        options = ["Make a new model", "Update old model"]
        choice = st.selectbox("", options)
        st.divider()

        import model_maker
        model = model_maker.model()
        format = [("green", "tick"), ("red", "close")]

        db = utils.tools_dir / "Dataset"
        try:
            model.load_dataset()
            idx = 0
        except:
            idx = 1
        finally:
            st.write(utils.pretty("Training dataset", colour=format[idx][0], bold=True, icon=format[idx][1]))

        if idx != 0:
            st.stop()

        if choice == options[0]:
            model.make_model()
        else:
            model.update_model()

        if st.button("Train model"):
            with st.spinner("Training model..."):
                model.train()

            model.visualise()

            if st.button("Save model"):
                name = f"{utils.getSession()}"
                model.save(name)
                st.write("You model was saved!")
                st.markdown("""To ensure that no important model is lost, you are required to 
                         change the saved model to 'face_recogniton.keras' yourself in the 
                         attendanceSystem / tools / models directory.""")
            