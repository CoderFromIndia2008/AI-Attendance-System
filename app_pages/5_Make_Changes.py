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

        import model_maker
        model = model_maker.model()
        format = [("green", "check"), ("red", "close")]
        try:
            model.load_dataset()
            idx = 0
        except Exception as e:
            st.write(e)
            idx = 1
        finally:
            st.write(utils.pretty("Training dataset is available", colour=format[idx][0], bold=True, icon=format[idx][1]))
        if idx != 0:
            st.stop()

        if st.button("Make & train model"):
            model.make_model()
            st.write(utils.pretty("A new model has been made.", colour="green", bold=True, icon="check"))
            st.write("")
            with st.spinner("Training model..."):
                model.train()
            st.write(utils.pretty("Your model has been trained.", colour="green", bold=True, icon="check"))
            model.visualise()

            if st.button("Save model"):
                name = f"{utils.getSession()}"
                model.save(name)
                st.write(utils.pretty("Your model has been saved in tools/models", colour="green", bold=True, icon="check"))
                st.markdown("""To ensure that no important model is lost, you are required to 
                         change the saved model to 'face_recogniton.keras' yourself in the 
                         attendanceSystem / tools / models directory.""")
            